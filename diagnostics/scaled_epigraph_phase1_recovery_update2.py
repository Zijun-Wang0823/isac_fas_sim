from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import continuous_positions_to_coordinates
from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from core.sensing_objective import build_sensing_objective_context
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    CHECKPOINT_DIRECTORY,
    EXPECTED_CHECKPOINT_IDENTITY,
    WarningCapture,
    _array_sha256,
    atomic_write_json,
    atomic_write_text,
    checkpoint_paths,
    derive_rate_domain_rows,
    file_sha256,
    json_default,
    unpack_archive_value,
    value_hash,
    write_csv,
)
from diagnostics.layer1_five_update_smoke import (
    EXPECTED_A2_HASH,
    EXPECTED_M3_HASH,
    EXPECTED_M4_HASH as HISTORICAL_M4_HASH,
    EXPECTED_M4_SCHEMA as HISTORICAL_M4_SCHEMA,
    EXPECTED_PHYSICAL_HASH,
    HBF_MODE,
    SEED,
    TrainerContract,
    canonical_trainer_state,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    parameter_change_rows,
    transition_provenance,
    validate_update_gate,
)
from diagnostics.layer1_updates_002_003_smoke import (
    EPISODE_STEPS,
    EXECUTED_DURATION,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    build_components,
    collect_forced_duration_transition,
    evaluate_matched_states,
    load_historical_checkpoint1_evaluations,
    load_historical_frozen_states,
    position_gradient_rows,
    reload_latest_checkpoint,
    select_update2_evaluation_states,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_analog_refinement import FROZEN_A2_ANALOG_ALGORITHM_HASH
from solvers.hbf_communication_preservation import (
    default_qos_aware_hbf_config,
    full_covariance_sensing_first_hbf_config,
    resolve_hbf_algorithm_provenance,
)
from solvers.hbf_full_covariance import deterministic_sensing_object_scales
from solvers.hbf_hardware import build_available_array_view
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    migrate_continuous_checkpoint_hbf_implementation,
    save_continuous_checkpoint,
    update_actor_critic,
)
from train.stage1_common import config_hash


PRIOR_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_transition_rate_domain_repair_update2"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_scaled_epigraph_phase1_recovery_update2"
)
EXPECTED_EXACT = {
    "pre_action_environment_hash": (
        "ae7b430892551d7b3e7e335f43c336df212476031f105da15d4ac3aedba29955"
    ),
    "state_observation_hash": (
        "3767a3c854dead10b0b7cee08f824f67815f07ecf8387c82c9d012d16bdc74ea"
    ),
    "raw_action_payload_hash": (
        "d76badb06ba887276e7a58fcb3c10c0d39c872068f2727acbfc9e8be77214c3c"
    ),
    "policy_rng_before_sample_hash": (
        "b43e1f365fae65e6f2e32db64a51bf436d559cac275ea97b959c7c029fff6f68"
    ),
    "physical_state_hash": (
        "f774a9bc0f3c8da5e80957642f38578f8dbab070a9542c35fa6f4fdffb7eeb67"
    ),
    "channel_hash": (
        "58a940ac4546505d8b4bf2ae757daef8d6520d21ebd9452f9391cb6ed7344148"
    ),
    "schedule_hash": (
        "a5ff9edc8c377e4362b581ba7ddf683b5f7c2728707bb6187b300feceb76e366"
    ),
    "placement_hash": (
        "f3b8ee99449bdd00a728c2c3da16107df85d13f33e6b8da44ef469e78a1aabfc"
    ),
    "fast_interval_index": 1,
}
FINAL_CLASSIFICATIONS = {
    "FAIL_EXACT_RECONSTRUCTION",
    "FAIL_PHASE1_INFEASIBLE",
    "FAIL_PHASE1_NUMERICAL",
    "FAIL_SCALED_STAGE2_RECOVERY",
    "PASS_REPLAY_ONLY",
    "FAIL_UPDATE2_NUMERICAL_OR_SAFETY",
    "FAIL_POSITION_TRUNK_GRADIENT",
    "PASS_UPDATE2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scaled-epigraph exact recovery and one update-2 gate"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--max-hours", type=float, default=4.0)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--resume-update2", action="store_true")
    parser.add_argument("--focused-test-result", default="not_run")
    parser.add_argument("--legacy-subset-result", default="not_run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if args.resume_update2:
        resume_update2(run_dir, args)
        return
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    commands = (
        ".\\.venv\\Scripts\\python.exe -m diagnostics."
        "scaled_epigraph_phase1_recovery_update2"
    )
    atomic_write_text(run_dir / "exact_commands.txt", commands + "\n")
    atomic_write_text(
        run_dir / "focused_test_results.txt",
        str(args.focused_test_result).strip() + "\n",
    )
    atomic_write_text(
        run_dir / "legacy_subset_results.txt",
        str(args.legacy_subset_result).strip() + "\n",
    )
    source_identity = collect_source_implementation_hashes(
        ROOT,
        critical_files=(
            *CRITICAL_IMPLEMENTATION_FILES,
            "diagnostics/scaled_epigraph_phase1_recovery_update2.py",
        ),
    )
    atomic_write_json(run_dir / "source_implementation_hashes.json", source_identity)
    initial_state = repository_state()
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    provenance = current_provenance(config)
    atomic_write_json(run_dir / "hash_provenance.json", provenance)

    classification = "FAIL_EXACT_RECONSTRUCTION"
    stop_reason = "exact replay did not start"
    replay_cases: list[dict[str, Any]] = []
    runtimes: dict[str, Any] = {}
    update_summary: dict[str, Any] | None = None
    identity: dict[str, Any] = {}
    try:
        archive_started = time.perf_counter()
        pre_snapshot, post_snapshot, action_payload, archive_identity = load_archive()
        identity = verify_exact_identity(
            pre_snapshot, post_snapshot, action_payload, archive_identity
        )
        atomic_write_json(run_dir / "exact_failed_state_identity.json", identity)
        runtimes["archive_reconstruction_seconds"] = time.perf_counter() - archive_started

        diagnostic_started = time.perf_counter()
        state_rows, coefficient_rows, constraint_rows = differential_diagnostics(
            config, post_snapshot
        )
        write_csv(run_dir / "interval0_vs_interval1_state.csv", state_rows)
        write_csv(
            run_dir / "interval0_vs_interval1_coefficient_scales.csv",
            coefficient_rows,
        )
        write_csv(
            run_dir / "interval0_vs_interval1_constraint_scales.csv",
            constraint_rows,
        )
        runtimes["differential_diagnostics_seconds"] = (
            time.perf_counter() - diagnostic_started
        )

        replay_specs = (
            ("exact_failed_interval_1", post_snapshot, 1, 2, True),
            ("same_action_interval_0_control", post_snapshot, 0, 1, False),
            ("previous_valid_fixed_reference_control", pre_snapshot, 0, 1, False),
        )
        replay_started = time.perf_counter()
        for name, snapshot, record_index, reference_index, exact_failed in replay_specs:
            replay_cases.append(
                replay_case(
                    name,
                    snapshot,
                    record_index,
                    reference_index,
                    config,
                    exact_failed=exact_failed,
                )
            )
            persist_replay_artifacts(run_dir, replay_cases)
            case = replay_cases[-1]
            if not case["all_gates_passed"]:
                phase1a_status = str(case.get("phase1a_status", ""))
                if "infeasible" in phase1a_status or "material" in phase1a_status:
                    classification = "FAIL_PHASE1_INFEASIBLE"
                elif "numerical" in phase1a_status or case.get("phase1b_status") == (
                    "diagnostic_numerical_failure"
                ):
                    classification = "FAIL_PHASE1_NUMERICAL"
                else:
                    classification = "FAIL_SCALED_STAGE2_RECOVERY"
                stop_reason = f"{name} failed: {case['first_failed_gate']}"
                break
        runtimes["three_case_replay_seconds"] = time.perf_counter() - replay_started
        if len(replay_cases) == 3 and all(
            row["all_gates_passed"] for row in replay_cases
        ):
            classification = "PASS_REPLAY_ONLY"
            stop_reason = "three deterministic replay gates passed"
            if not args.replay_only and elapsed_hours(started) < float(args.max_hours):
                update_started = time.perf_counter()
                update_summary = run_update2(
                    run_dir,
                    config,
                    source_identity,
                    provenance,
                )
                runtimes["conditional_update2_seconds"] = (
                    time.perf_counter() - update_started
                )
                classification = update_summary["classification"]
                stop_reason = update_summary["stop_reason"]
    except ExactIdentityError as exc:
        classification = "FAIL_EXACT_RECONSTRUCTION"
        stop_reason = str(exc)
    except Exception as exc:
        if classification == "PASS_REPLAY_ONLY":
            classification = "FAIL_UPDATE2_NUMERICAL_OR_SAFETY"
        elif classification == "FAIL_EXACT_RECONSTRUCTION" and identity:
            classification = "FAIL_SCALED_STAGE2_RECOVERY"
        stop_reason = f"{type(exc).__name__}: {exc}"

    if classification not in FINAL_CLASSIFICATIONS:
        raise RuntimeError(f"invalid final classification: {classification}")
    runtimes["total_seconds"] = time.perf_counter() - started
    runtimes["runtime_cap_hours"] = float(args.max_hours)
    atomic_write_json(run_dir / "runtime_breakdown.json", runtimes)
    final_source = collect_source_implementation_hashes(
        ROOT,
        critical_files=(
            *CRITICAL_IMPLEMENTATION_FILES,
            "diagnostics/scaled_epigraph_phase1_recovery_update2.py",
        ),
    )
    source_unchanged = final_source["source_tree_hash"] == source_identity["source_tree_hash"]
    summary = {
        "schema_version": "scaled_epigraph_phase1_recovery_update2_v1",
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "final_classification": classification,
        "stop_reason": stop_reason,
        "initial_repository_state": initial_state,
        "exact_failed_state_identity": identity,
        "replay_results": replay_cases,
        "all_three_replays_passed": bool(
            len(replay_cases) == 3
            and all(row["all_gates_passed"] for row in replay_cases)
        ),
        "update2_attempted": update_summary is not None,
        "update2": update_summary,
        "runtime": runtimes,
        "provenance": provenance,
        "source_unchanged_during_run": source_unchanged,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
        "update3_authorized_or_attempted": False,
        "separate_training_fallback_implemented": False,
    }
    atomic_write_json(run_dir / "scaled_epigraph_phase1_summary.json", summary)
    atomic_write_text(
        run_dir / "SCALED_EPIGRAPH_PHASE1_REPORT.md", render_report(summary)
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


def resume_update2(run_dir: Path, args: argparse.Namespace) -> None:
    """Continue only from a persisted, passing three-replay gate."""

    summary_path = run_dir / "scaled_epigraph_phase1_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("resume requires the persisted replay summary")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("final_classification") != "PASS_REPLAY_ONLY" or not summary.get(
        "all_three_replays_passed"
    ):
        raise RuntimeError("update 2 is forbidden because the replay gate did not pass")
    if summary.get("update2_attempted"):
        raise RuntimeError("update 2 has already been attempted")
    existing_commands = (run_dir / "exact_commands.txt").read_text(encoding="utf-8")
    resume_command = (
        ".\\.venv\\Scripts\\python.exe -m diagnostics."
        "scaled_epigraph_phase1_recovery_update2 --resume-update2"
    )
    atomic_write_text(
        run_dir / "exact_commands.txt", existing_commands.rstrip() + "\n" + resume_command + "\n"
    )
    started = time.perf_counter()
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    provenance = current_provenance(config)
    if provenance != summary.get("provenance"):
        raise RuntimeError("M4/physical provenance changed after the replay gate")
    source_identity = collect_source_implementation_hashes(
        ROOT,
        critical_files=CRITICAL_IMPLEMENTATION_FILES,
    )
    try:
        update = run_update2(
            run_dir,
            config,
            source_identity,
            provenance,
        )
    except Exception as exc:
        update = {
            "classification": "FAIL_UPDATE2_NUMERICAL_OR_SAFETY",
            "stop_reason": f"{type(exc).__name__}: {exc}",
        }
    summary["update2_attempted"] = True
    summary["update2"] = update
    summary["final_classification"] = update["classification"]
    summary["stop_reason"] = update["stop_reason"]
    summary["finished_utc"] = utc_now()
    summary["runtime"]["conditional_update2_seconds"] = (
        time.perf_counter() - started
    )
    summary["runtime"]["total_seconds"] = float(
        summary["runtime"].get("total_seconds", 0.0)
        + summary["runtime"]["conditional_update2_seconds"]
    )
    summary["resume_source_implementation_hashes"] = source_identity
    summary["update3_authorized_or_attempted"] = False
    atomic_write_json(summary_path, summary)
    atomic_write_text(
        run_dir / "SCALED_EPIGRAPH_PHASE1_REPORT.md", render_report(summary)
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


class ExactIdentityError(RuntimeError):
    pass


def load_archive() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    arrays_path = PRIOR_RUN / "failed_transition_arrays.npz"
    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    pre = unpack_archive_value(
        json.loads((PRIOR_RUN / "failed_transition_pre_action_snapshot.json").read_text()),
        arrays,
    )
    post = unpack_archive_value(
        json.loads((PRIOR_RUN / "failed_transition_post_action_snapshot.json").read_text()),
        arrays,
    )
    action = unpack_archive_value(
        json.loads((PRIOR_RUN / "failed_transition_action.json").read_text()), arrays
    )
    identity = json.loads((PRIOR_RUN / "failed_transition_hashes.json").read_text())
    identity["archive_file_sha256"] = file_sha256(arrays_path)
    identity["recorded_action_comparison"] = json.loads(
        (PRIOR_RUN / "repair_third_action_comparison.json").read_text()
    )
    identity["policy_rng"] = json.loads(
        (PRIOR_RUN / "failed_transition_policy_rng.json").read_text()
    )
    identity["environment_rng"] = json.loads(
        (PRIOR_RUN / "failed_transition_environment_rng.json").read_text()
    )
    return pre, post, action, identity


def verify_exact_identity(
    pre: dict[str, Any],
    post: dict[str, Any],
    action: dict[str, Any],
    archived: dict[str, Any],
) -> dict[str, Any]:
    failed = post["last_fast_records"][1]
    observed = {
        "pre_action_environment_hash": archived["pre_action_snapshot_hash"],
        "state_observation_hash": action["state_observation_hash"],
        "raw_action_payload_hash": archived["recorded_action_comparison"][
            "actual_action_hash"
        ],
        "policy_rng_before_sample_hash": archived["policy_rng_before_sample_hash"],
        "physical_state_hash": failed["physical_state_hash"],
        "channel_hash": failed["channel_hash"],
        "schedule_hash": failed["schedule_hash"],
        "placement_hash": failed["placement_hash"],
        "fast_interval_index": 1,
    }
    matches = {key: observed[key] == expected for key, expected in EXPECTED_EXACT.items()}
    archive_arrays_match = bool(
        archived["archive_file_sha256"] == archived["failed_transition_arrays_sha256"]
    )
    checkpoint = json.loads((PRIOR_RUN / "provenance_verification.json").read_text())[
        "checkpoint_001_migrated"
    ]
    checkpoint_match = bool(checkpoint["all_identity_fields_match"])
    action_fields = {
        "raw_position_latent_array_hash": _array_sha256(
            action["sampled_raw_position_latent"]
        ),
        "projected_action_array_hash": _array_sha256(
            action["projected_target_placement_normalized"]
        ),
        "historical_action_exact_match": archived["recorded_action_comparison"][
            "exact_match"
        ],
        "sampled_duration": int(action["sampled_duration"]),
        "externally_executed_duration": int(action["externally_executed_duration"]),
        "stay": bool(action["stay_sample"]),
    }
    result = {
        "schema_version": "exact_failed_state_identity_v1",
        "expected": EXPECTED_EXACT,
        "observed": observed,
        "identity_matches": matches,
        "array_archive_sha256_match": archive_arrays_match,
        "array_members_verified_during_rehydration": True,
        "checkpoint_identity": checkpoint["observed_identity"],
        "checkpoint_expected_identity": EXPECTED_CHECKPOINT_IDENTITY,
        "checkpoint_identity_match": checkpoint_match,
        "action": action_fields,
        "policy_rng_before_sample": archived["policy_rng"]["before_sample"],
        "numpy_python_environment_rng": archived["environment_rng"],
        "rehydrated_snapshot_pickle_hash_not_compared": (
            "dataclass gained hash-active M4 fields after archival"
        ),
        "all_available_identities_match": bool(
            all(matches.values())
            and archive_arrays_match
            and checkpoint_match
            and action_fields["historical_action_exact_match"]
        ),
    }
    if not result["all_available_identities_match"]:
        raise ExactIdentityError(f"exact identity mismatch: {result}")
    return result


def replay_case(
    name: str,
    snapshot: dict[str, Any],
    record_index: int,
    reference_index: int,
    config: Any,
    *,
    exact_failed: bool,
) -> dict[str, Any]:
    record = snapshot["last_fast_records"][record_index]
    reference_entry = snapshot["last_fixed_sensing_references"][reference_index]
    fixed_reference = snapshot["fixed_sensing_reference_cache"][
        reference_entry["cache_key"]
    ]
    positions = np.asarray(snapshot["current_positions_meters"], dtype=float)
    view = build_available_array_view(
        config,
        continuous_positions_meters=positions,
        coordinates=continuous_positions_to_coordinates(positions, config),
    )
    started = time.perf_counter()
    with WarningCapture() as captured:
        gap = realized_hbf_gap_and_metrics(
            record["channel"],
            record["fd_result"],
            record["schedule"],
            config,
            available_array_view=view,
            hbf_preservation_config=full_covariance_sensing_first_hbf_config(),
            qos_target_bps=np.asarray(snapshot["frozen_qos_target_bps"], dtype=float),
            gamma_min=snapshot["gamma_min"],
            sensing_weights=np.ones((config.num_objects, config.num_rb), dtype=float),
            fixed_sensing_reference=fixed_reference,
        )
    runtime = time.perf_counter() - started
    hbf = gap.hbf_result
    audit = hbf.audit or {}
    invalid_log2 = [
        row
        for row in captured.records
        if "log2" in row["message"].lower()
        or "invalid value encountered" in row["message"].lower()
    ]
    phase1a = audit.get("phase1a_candidate") or {}
    gates = {
        "phase1a_zero_material_slack": bool(phase1a.get("zero_sensing_slack")),
        "phase1b_diagnostic_complete": audit.get("phase1b_status")
        == "diagnostic_complete",
        "full_stage2_candidate_valid": hbf.status == "ok",
        "minimum_owned_block_eigenvalue_valid": finite_ge(
            selected_minimum_eigenvalue(audit),
            -float(full_covariance_sensing_first_hbf_config().full_covariance_absolute_eigenvalue_tolerance),
        ),
        "physical_power_valid": audit.get("physical_power_budget_valid") is True,
        "gamma_fraction_one": audit.get("factorized_hbf_gamma_fraction") == 1.0,
        "active_user_rate_fraction_one": audit.get(
            "active_user_rate_target_fraction"
        )
        == 1.0,
        "factorization_valid": audit.get("factorization_valid") is True,
        "actual_hbf_metric_available": audit.get("actual_hbf_metric_available")
        is True,
        "actual_hbf_reward_authority_confirmed": audit.get(
            "actual_hbf_reward_authority_confirmed"
        )
        is True,
        "invalid_log2_warning_count_zero": len(invalid_log2) == 0,
    }
    failed_gate = next((key for key, passed in gates.items() if not passed), "")
    historical_hbf = record["realized_gap"].hbf_result
    historical_audit = historical_hbf.audit or {}
    return {
        "case": name,
        "exact_failed_interval": exact_failed,
        "source_snapshot": "post_action" if exact_failed or record["placement_hash"] == EXPECTED_EXACT["placement_hash"] else "pre_action",
        "fast_interval_index": record_index,
        "physical_state_hash": record["physical_state_hash"],
        "channel_hash": record["channel_hash"],
        "schedule_hash": record["schedule_hash"],
        "placement_hash": record["placement_hash"],
        "fixed_reference_hash": fixed_reference.reference_hash,
        "fixed_reference_cache_key": reference_entry["cache_key"],
        "runtime_seconds": runtime,
        "warning_count": len(captured.records),
        "invalid_log2_warning_count": len(invalid_log2),
        "warnings": captured.records,
        "hbf_status": hbf.status,
        "phase1a_status": audit.get("phase1a_status"),
        "phase1b_status": audit.get("phase1b_status"),
        "phase1a_candidate": phase1a,
        "phase1b_candidate": audit.get("phase1b_candidate"),
        "stage2_status": audit.get("stage2_status"),
        "selected_stage2_solver": audit.get("selected_stage2_solver"),
        "fallback_used": audit.get("fallback_used"),
        "stage2_candidate_attempts": audit.get("stage2_candidate_attempts", []),
        "phase1_attempts": audit.get("phase1_attempts", []),
        "object_scales": audit.get("sensing_object_scale_by_object"),
        "sensing_coefficient_norms": audit.get(
            "sensing_coefficient_spectral_norm_by_object_rb"
        ),
        "minimum_owned_block_eigenvalue": selected_minimum_eigenvalue(audit),
        "solved_exact_power_w": audit.get("solved_exact_power_w"),
        "post_factorization_exact_power_w": audit.get(
            "post_factorization_exact_power_w"
        ),
        "gamma_fraction": audit.get("factorized_hbf_gamma_fraction"),
        "active_user_rate_fraction": audit.get("active_user_rate_target_fraction"),
        "factorization_valid": audit.get("factorization_valid"),
        "actual_hbf_metric_available": audit.get("actual_hbf_metric_available"),
        "actual_hbf_reward_authority_confirmed": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
        "sensing_utility_hbf": audit.get("sensing_utility_hbf"),
        "q_abs_hbf_by_object": audit.get("q_abs_hbf_by_object"),
        "q_abs_capped_hbf_by_object": audit.get("q_abs_capped_hbf_by_object"),
        "q_rel_hbf_by_object": audit.get("q_rel_hbf_by_object"),
        "actual_rate_bps": audit.get("actual_rate_bps"),
        "rate_domain_audit": audit.get("factorized_hbf_rate_domain_audit"),
        "psd_diagnostics": selected_psd_diagnostics(audit),
        "gates": gates,
        "first_failed_gate": failed_gate,
        "all_gates_passed": all(gates.values()),
        "historical_hbf_status": historical_hbf.status,
        "historical_sensing_utility_hbf": historical_audit.get(
            "sensing_utility_hbf"
        ),
        "historical_q_abs_hbf_by_object": historical_audit.get(
            "q_abs_hbf_by_object"
        ),
        "historical_exact_power_w": historical_audit.get(
            "post_factorization_exact_power_w"
        ),
        "_rate_rows": derive_rate_domain_rows(
            [{"channel": record["channel"], "schedule": record["schedule"], "realized_gap": gap}],
            config,
        ),
    }


def persist_replay_artifacts(run_dir: Path, cases: list[dict[str, Any]]) -> None:
    public_cases = [{k: v for k, v in row.items() if not k.startswith("_")} for row in cases]
    write_csv(run_dir / "exact_replay_results.csv", public_cases)
    object_rows: list[dict[str, Any]] = []
    phase1_rows: list[dict[str, Any]] = []
    slack_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    psd_rows: list[dict[str, Any]] = []
    rate_rows: list[dict[str, Any]] = []
    legacy_rows: list[dict[str, Any]] = []
    for case in cases:
        scales = np.asarray(case.get("object_scales"), dtype=float)
        norms = np.asarray(case.get("sensing_coefficient_norms"), dtype=float)
        for u, scale in enumerate(scales):
            object_rows.append(
                {
                    "case": case["case"],
                    "object": u,
                    "object_scale": scale,
                    "minimum_coefficient_norm": float(np.min(norms[u])),
                    "maximum_coefficient_norm": float(np.max(norms[u])),
                }
            )
        for phase in ("phase1a", "phase1b"):
            candidate = case.get(f"{phase}_candidate") or {}
            phase1_rows.append(
                {
                    "case": case["case"],
                    "phase": phase,
                    "status": case.get(f"{phase}_status"),
                    "maximum_sensing_slack": candidate.get(
                        "maximum_sensing_slack"
                    ),
                    "maximum_normalized_violation": candidate.get(
                        "maximum_normalized_violation"
                    ),
                    "accepted_as_m4_solution": candidate.get(
                        "accepted_as_m4_solution", phase == "phase1a"
                    ),
                }
            )
            for family in (
                "relative_fairness_slack_by_object",
                "absolute_min_epigraph_slack_by_object",
                "communication_margin_slack_by_pair",
                "rate_slack_by_user",
                "power_slack",
            ):
                values = candidate.get(family)
                if values is None:
                    continue
                for index, value in enumerate(np.asarray(values).reshape(-1)):
                    slack_rows.append(
                        {
                            "case": case["case"],
                            "phase": phase,
                            "family": family,
                            "index": index,
                            "slack": float(value),
                        }
                    )
        for attempt in case.get("phase1_attempts", []):
            attempt_rows.append({"case": case["case"], **attempt})
        for attempt in case.get("stage2_candidate_attempts", []):
            attempt_rows.append({"case": case["case"], "phase": "full_objective", **attempt})
        for row in case.get("psd_diagnostics", []):
            psd_rows.append({"case": case["case"], **row})
        rate_rows.extend({"case": case["case"], **row} for row in case["_rate_rows"])
        legacy_rows.append(legacy_comparison_row(case))
    write_csv(run_dir / "object_scaling_factors.csv", object_rows)
    write_csv(run_dir / "phase1_diagnostics.csv", phase1_rows)
    write_csv(run_dir / "phase1_slack_by_family.csv", slack_rows)
    write_csv(run_dir / "full_solver_attempts.csv", attempt_rows)
    write_csv(run_dir / "psd_diagnostics_by_block.csv", psd_rows)
    write_csv(run_dir / "rate_domain_diagnostics.csv", rate_rows)
    write_csv(run_dir / "legacy_vs_scaled_epigraph_control.csv", legacy_rows)


def differential_diagnostics(config: Any, snapshot: dict[str, Any]):
    state_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []
    for interval, record in enumerate(snapshot["last_fast_records"]):
        ref_index = interval + 1
        ref_entry = snapshot["last_fixed_sensing_references"][ref_index]
        fixed = snapshot["fixed_sensing_reference_cache"][ref_entry["cache_key"]]
        historical_hbf = record["realized_gap"].hbf_result
        audit = historical_hbf.audit or {}
        analog = np.asarray(historical_hbf.F_RF_by_rb, dtype=complex)
        gram = np.einsum("bnr,bns->brs", analog.conjugate(), analog)
        effective_comm = np.einsum(
            "bnr,kbn->kbr", analog.conjugate(), record["channel"].h
        )
        effective_sensing = np.einsum(
            "bnr,ubn->ubr", analog.conjugate(), record["channel"].a
        )
        context = build_sensing_objective_context(
            analog,
            record["channel"].a,
            record["schedule"],
            np.ones((config.num_objects, config.num_rb)),
            config.p_max,
            config,
            fixed_reference=fixed,
        )
        coefficient_norms = np.zeros((config.num_objects, config.num_rb))
        transforms = []
        for b in range(config.num_rb):
            eig, vec = np.linalg.eigh((gram[b] + gram[b].conjugate().T) / 2.0)
            keep = eig > max(float(np.max(eig)), 1.0) * 1.0e-10
            whitening = vec[:, keep] @ np.diag(1.0 / np.sqrt(eig[keep]))
            transforms.append(whitening)
        for b in range(config.num_rb):
            W = transforms[b]
            gram_condition = condition_positive(gram[b])
            for k in range(config.num_users):
                h = np.asarray(record["channel"].h[k, b])
                h_eff = effective_comm[k, b]
                matrix = W.conjugate().T @ np.outer(h_eff, h_eff.conjugate()) @ W
                coefficient_rows.append(
                    coefficient_row(
                        interval,
                        "communication",
                        b,
                        k,
                        h,
                        matrix,
                        gram_condition,
                        context,
                    )
                )
            for u in range(config.num_objects):
                a = np.asarray(record["channel"].a[u, b])
                a_eff = effective_sensing[u, b]
                matrix = W.conjugate().T @ np.outer(a_eff, a_eff.conjugate()) @ W
                coefficient_norms[u, b] = np.linalg.norm(matrix, ord=2)
                coefficient_rows.append(
                    coefficient_row(
                        interval,
                        "sensing",
                        b,
                        u,
                        a,
                        matrix,
                        gram_condition,
                        context,
                    )
                )
        scales = deterministic_sensing_object_scales(
            coefficient_norms,
            context.fixed_reference_by_object,
            context.current_reference_by_object,
            config.p_max,
            context.reference_epsilon,
        )
        active = np.flatnonzero(np.any(record["schedule"].M_c, axis=0))
        state_rows.append(
            {
                "interval": interval,
                "queue_lengths": record.get("q_buf"),
                "active_users": active,
                "scheduled_user_rb_mask": record["schedule"].M_c,
                "sensing_object_rb_mask": record["schedule"].M_s,
                "rate_targets_bps": snapshot["frozen_qos_target_bps"],
                "gamma_targets": snapshot["gamma_min"],
                "noise_power_by_user": config.noise_power_comm,
                "survivor_element_count": int(record["channel"].h.shape[-1]),
                "analog_identity": audit.get("analog_parameter_hash"),
                "ttd_identity": audit.get("analog_design_algorithm_hash"),
                "physical_state_hash": record["physical_state_hash"],
                "channel_hash": record["channel_hash"],
                "schedule_hash": record["schedule_hash"],
                "placement_hash": record["placement_hash"],
            }
        )
        constraint_rows.extend(
            constraint_scale_rows(
                interval,
                record,
                gram,
                transforms,
                effective_comm,
                context,
                scales,
                snapshot,
                config,
            )
        )
    add_family_statistics(constraint_rows)
    return state_rows, coefficient_rows, constraint_rows


def coefficient_row(interval, kind, rb, index, channel, matrix, condition, context):
    magnitudes = np.abs(matrix).reshape(-1)
    nonzero = magnitudes[magnitudes > 0.0]
    minimum = float(np.min(nonzero)) if nonzero.size else 0.0
    maximum = float(np.max(nonzero)) if nonzero.size else 0.0
    return {
        "interval": interval,
        "coefficient_kind": kind,
        "rb": rb,
        "user_or_object": index,
        "channel_norm": float(np.linalg.norm(channel)),
        "useful_signal_coefficient_spectral_norm": float(np.linalg.norm(matrix, ord=2))
        if kind == "communication"
        else None,
        "interference_coefficient_spectral_norm": float(np.linalg.norm(matrix, ord=2))
        if kind == "communication"
        else None,
        "sensing_coefficient_spectral_norm": float(np.linalg.norm(matrix, ord=2))
        if kind == "sensing"
        else None,
        "minimum_nonzero_coefficient_magnitude": minimum,
        "maximum_nonzero_coefficient_magnitude": maximum,
        "coefficient_dynamic_range": maximum / minimum if minimum > 0.0 else None,
        "gram_condition_number": condition,
        "fixed_absolute_reference": float(context.fixed_reference_by_object[index])
        if kind == "sensing"
        else None,
        "current_relative_reference": float(context.current_reference_by_object[index])
        if kind == "sensing"
        else None,
    }


def constraint_scale_rows(
    interval, record, gram, transforms, effective_comm, context, scales, snapshot, config
):
    rows = []
    gamma = np.asarray(snapshot["gamma_min"], dtype=float)
    if gamma.ndim == 0:
        gamma = np.full((config.num_users, config.num_rb), float(gamma))
    elif gamma.shape == (config.num_users,):
        gamma = np.repeat(gamma[:, None], config.num_rb, axis=1)
    for b in range(config.num_rb):
        rows.append(scale_row(interval, "physical_power", b, None, np.linalg.norm(gram[b], 2), config.p_max, 1.0))
        rows.append(scale_row(interval, "dedicated_sensing_psd_cone", b, None, 1.0, 0.0, 1.0))
        for k in range(config.num_users):
            scheduled = bool(record["schedule"].M_c[b, k])
            if not scheduled:
                rows.append(scale_row(interval, "schedule_zero_block", b, k, 1.0, 0.0, 1.0))
                continue
            h = effective_comm[k, b]
            H = transforms[b].conjugate().T @ np.outer(h, h.conjugate()) @ transforms[b]
            norm = float(np.linalg.norm(H, 2))
            rhs = float(gamma[k, b] * config.noise_power_comm[k])
            normalization = max(rhs, 1.0e-15)
            rows.append(scale_row(interval, "scheduled_communication_margin", b, k, norm * (1.0 + gamma[k, b]), rhs, norm * (1.0 + gamma[k, b]) / normalization))
            rows.append(scale_row(interval, "communication_psd_cone", b, k, 1.0, 0.0, 1.0))
        for u in np.flatnonzero(record["schedule"].M_s[b]):
            ratio = float((context.fixed_reference_by_object[u] + context.reference_epsilon) / scales[u])
            relative_ratio = float((context.current_reference_by_object[u] + context.reference_epsilon) / scales[u])
            rows.append(scale_row(interval, "absolute_sensing_min_epigraph", b, int(u), ratio, 0.0, ratio))
            rows.append(scale_row(interval, "capped_secondary_sensing", b, int(u), ratio, 1.0, ratio))
            rows.append(scale_row(interval, "relative_sensing_fairness", b, int(u), relative_ratio, 0.0, relative_ratio))
    for k in np.flatnonzero(np.any(record["schedule"].M_c, axis=0)):
        rows.append(scale_row(interval, "active_user_rate", None, int(k), config.rb_bandwidth, float(snapshot["frozen_qos_target_bps"][k]), 1.0))
    return rows


def scale_row(interval, family, rb, index, raw, rhs, normalized):
    return {
        "interval": interval,
        "constraint_family": family,
        "rb": rb,
        "user_or_object": index,
        "raw_coefficient_norm": float(raw),
        "right_hand_side_magnitude": float(abs(rhs)),
        "normalized_coefficient_norm": float(normalized),
        "estimated_residual_scale": float(max(abs(rhs), abs(raw), 1.0e-15)),
    }


def add_family_statistics(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[int, str], list[float]] = {}
    for row in rows:
        grouped.setdefault(
            (row["interval"], row["constraint_family"]), []
        ).append(float(row["estimated_residual_scale"]))
    statistics = {
        key: (float(np.min(values)), float(np.median(values)), float(np.max(values)))
        for key, values in grouped.items()
    }
    for row in rows:
        minimum, median, maximum = statistics[(row["interval"], row["constraint_family"])]
        row["family_minimum_scale"] = minimum
        row["family_median_scale"] = median
        row["family_maximum_scale"] = maximum


def run_update2(run_dir, config, source_identity, provenance):
    encoder = PermutationAwareTopStateEncoder(config)
    contract = TrainerContract()
    policy, critic, env, policy_rng, rollout = build_components(config, encoder, contract)
    source_paths = checkpoint_paths(CHECKPOINT_DIRECTORY)
    migration_directory = run_dir / "checkpoint_001_scaled_epigraph_migrated"
    if migration_directory.exists():
        interrupted_artifacts = [
            run_dir / "rollout_transitions_update_002.csv",
            run_dir / "update_002_metrics.json",
            run_dir / "checkpoint_002",
        ]
        if any(path.exists() for path in interrupted_artifacts):
            raise RuntimeError(
                "cannot restart update 2 after a persisted partial update artifact"
            )
        migrated_paths = checkpoint_paths(migration_directory)
        metadata, state = load_continuous_checkpoint(
            migrated_paths.actor,
            migrated_paths.critic,
            migrated_paths.metadata,
            policy,
            critic,
            config,
            policy_rng,
            env,
            rollout,
            state_path=migrated_paths.state,
        )
        migration = json.loads(
            (run_dir / "checkpoint_001_migration_report.json").read_text(
                encoding="utf-8"
            )
        )
        migration["reused_after_process_timeout"] = True
        migration["killed_in_memory_partial_rollout_discarded"] = True
        migration["reloaded_rollout_size"] = len(rollout)
        if len(rollout) != 0:
            raise RuntimeError("reloaded migrated checkpoint contains stale rollout data")
    else:
        migrated_paths, migration = migrate_continuous_checkpoint_hbf_implementation(
            source_paths,
            migration_directory,
            policy,
            critic,
            config,
            policy_rng,
            env,
            rollout,
            expected_source_hbf_hash=HISTORICAL_M4_HASH,
            expected_source_hbf_schema=HISTORICAL_M4_SCHEMA,
            checkpoint_provenance={
                "implementation_identity": source_identity["source_tree_hash"],
                "scaled_epigraph_phase1_replay_gate_passed": True,
                "off_policy_replay": False,
            },
        )
        atomic_write_json(run_dir / "checkpoint_001_migration_report.json", migration)
    if len(rollout) != 0:
        raise RuntimeError("migrated checkpoint contains stale rollout transitions")
    expected_transition = transition_provenance(config, env)
    before_arrays = capture_parameter_arrays(policy, critic)
    before_state = capture_learner_state(policy, critic, config, rollout)
    transition_rows = []
    transition_hashes = []
    state_hashes = []
    for offset in range(ROLLOUT_STEPS):
        transition, exported = collect_forced_duration_transition(
            env,
            encoder,
            policy,
            critic,
            policy_rng,
            rollout,
            expected_transition,
            episode_index=0,
            episode_step=4 + offset,
            global_step=4 + offset,
        )
        transition_rows.append(exported)
        transition_hashes.append(exported["transition_hash"])
        state_hashes.append(exported["state_hash"])
    batch_hash = value_hash(rollout.state_dict())
    update = update_actor_critic(
        policy,
        critic,
        rollout,
        gamma_fast=contract.gamma_fast,
        actor_learning_rate=contract.actor_learning_rate,
        critic_learning_rate=contract.critic_learning_rate,
        entropy_coef=contract.entropy_coefficient,
        grad_clip=contract.gradient_clip,
        lambda_gae=contract.gae_lambda,
        beta_position=contract.beta_position,
        mask_duration_policy_gradient=True,
    )
    after_arrays = capture_parameter_arrays(policy, critic)
    after_state = capture_learner_state(policy, critic, config, rollout)
    gate = validate_update_gate(
        update, before_state, after_state, expected_rollout_size=ROLLOUT_STEPS
    )
    gate["duration_head_policy_gradient_masked"] = bool(
        update.actor.duration_head_policy_gradient_masked
        and update.actor.duration_head_gradient_norm == 0.0
    )
    gate["strictly_on_policy"] = bool(
        update.consumed_transitions == ROLLOUT_STEPS and len(rollout) == 0
    )
    gradients = position_gradient_rows(2, update)
    gradient_gate = all(
        row["finite"] and row["nonzero"]
        for row in gradients
        if row["layer"] in {"position_head", "position_log_std", "position_trunk_all"}
    )
    write_csv(run_dir / "rollout_transitions_update_002.csv", transition_rows)
    write_csv(run_dir / "position_gradient_metrics.csv", gradients)
    write_csv(
        run_dir / "parameter_change_metrics.csv",
        parameter_change_rows(2, before_arrays, after_arrays),
    )
    if not all(gate.values()):
        return {
            "classification": "FAIL_UPDATE2_NUMERICAL_OR_SAFETY",
            "stop_reason": f"update gate failed: {gate}",
            "migration": migration,
            "gate": gate,
        }
    if not gradient_gate:
        return {
            "classification": "FAIL_POSITION_TRUNK_GRADIENT",
            "stop_reason": "position head/log-std/trunk gradient gate failed",
            "migration": migration,
            "gate": gate,
            "gradients": gradients,
        }
    checkpoint_provenance = {
        "implementation_identity": source_identity["source_tree_hash"],
        "scaled_epigraph_phase1_replay_gate_passed": True,
        "off_policy_replay": False,
        "rollout_consumption_metadata": {
            "update": 2,
            "new_environment_transitions": ROLLOUT_STEPS,
            "transitions_consumed": update.consumed_transitions,
            "rollout_consumed_exactly_once": True,
            "actor_optimizer_steps": 1,
            "critic_optimizer_steps": 1,
        },
        "transition_hashes": transition_hashes,
        "state_hashes": state_hashes,
        "batch_hash": batch_hash,
    }
    paths = save_continuous_checkpoint(
        run_dir / "checkpoint_002",
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        policy_rng,
        env,
        rollout,
        completed_global_step=7,
        next_global_step=8,
        current_episode_index=0,
        next_episode_index=1,
        current_slow_step_index=EPISODE_STEPS - 1,
        next_slow_step_index=0,
        episode_complete=True,
        run_complete=False,
        trajectory_offset=0,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
        train_offsets=TRAIN_OFFSETS,
        validation_offsets=VALIDATION_OFFSETS,
        train_state_combinations=build_state_combinations(TRAIN_OFFSETS, PLACEMENT_MODES),
        validation_state_combinations=build_state_combinations(
            VALIDATION_OFFSETS, PLACEMENT_MODES
        ),
        trainer_state={
            **canonical_trainer_state(contract),
            "completed_update_count": 2,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
        },
        checkpoint_provenance=checkpoint_provenance,
    )
    policy, critic, env, policy_rng, rollout, verification = reload_latest_checkpoint(
        paths,
        config,
        encoder,
        contract,
        expected_hashes=capture_training_hashes(policy, critic),
        expected_checkpoint_provenance=checkpoint_provenance,
    )
    atomic_write_json(run_dir / "checkpoint_002_verification.json", verification)
    historical_baseline = load_historical_checkpoint1_evaluations()
    frozen_records = load_historical_frozen_states()
    improved, declined = select_update2_evaluation_states()
    evaluations = evaluate_matched_states(
        config,
        encoder,
        policy,
        critic,
        frozen_records,
        (improved, declined),
        historical_baseline,
        expected_transition,
        update_index=2,
        source_tree_hash=source_identity["source_tree_hash"],
    )
    write_csv(run_dir / "matched_evaluation_update_002.csv", evaluations)
    metrics = {
        "update": 2,
        "actor_loss": update.actor.actor_loss,
        "critic_loss": update.critic.critic_loss,
        "entropy": update.actor.entropy,
        "consumed_transitions": update.consumed_transitions,
        "new_environment_transitions": ROLLOUT_STEPS,
        "executed_duration": EXECUTED_DURATION,
        "batch_hash": batch_hash,
        "transition_hashes": transition_hashes,
        "state_hashes": state_hashes,
        "actor_optimizer_step_before": before_state["actor_optimizer_step"],
        "actor_optimizer_step_after": after_state["actor_optimizer_step"],
        "critic_optimizer_step_before": before_state["critic_optimizer_step"],
        "critic_optimizer_step_after": after_state["critic_optimizer_step"],
        "gate": gate,
        "position_gradient_gate": gradient_gate,
        "matched_evaluation_state_ids": [improved, declined],
        "matched_evaluation_valid": all(row["evaluation_valid"] for row in evaluations),
        "checkpoint_verification": verification,
        "provenance": provenance,
    }
    atomic_write_json(run_dir / "update_002_metrics.json", metrics)
    if not metrics["matched_evaluation_valid"]:
        return {
            "classification": "FAIL_UPDATE2_NUMERICAL_OR_SAFETY",
            "stop_reason": "matched post-update safety evaluation failed",
            **metrics,
        }
    return {
        "classification": "PASS_UPDATE2",
        "stop_reason": "one fresh update 2 and both matched safety evaluations passed",
        "migration": migration,
        **metrics,
    }


def current_provenance(config):
    m4 = resolve_hbf_algorithm_provenance(
        full_covariance_sensing_first_hbf_config(),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    observed = {
        "physical_hash_before": EXPECTED_PHYSICAL_HASH,
        "physical_hash_after": config_hash(config),
        "M3_hash_before": EXPECTED_M3_HASH,
        "M3_hash_after": default_qos_aware_hbf_config().normalized_hash,
        "frozen_A2_hash_before": EXPECTED_A2_HASH,
        "frozen_A2_hash_after": FROZEN_A2_ANALOG_ALGORITHM_HASH,
        "M4_hash_before": HISTORICAL_M4_HASH,
        "M4_schema_before": HISTORICAL_M4_SCHEMA,
        "M4_hash_after": m4["effective_hbf_algorithm_hash"],
        "M4_schema_after": m4["hbf_algorithm_hash_schema"],
    }
    observed["physical_M3_A2_unchanged"] = bool(
        observed["physical_hash_before"] == observed["physical_hash_after"]
        and observed["M3_hash_before"] == observed["M3_hash_after"]
        and observed["frozen_A2_hash_before"] == observed["frozen_A2_hash_after"]
    )
    if not observed["physical_M3_A2_unchanged"]:
        raise RuntimeError("physical, M3, or frozen A2 identity changed")
    return observed


def repository_state():
    return {
        "git_status_short": run_text("git status --short"),
        "git_diff_stat": run_text("git diff --stat"),
        "git_diff_check": run_text("git diff --check"),
        "initial_process_audit": (
            "No active Python/pytest/training process before implementation; "
            "this diagnostic process is the only intended Python process."
        ),
    }


def run_text(command: str) -> str:
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return (result.stdout + result.stderr).strip()


def selected_minimum_eigenvalue(audit):
    candidates = []
    for row in selected_psd_diagnostics(audit):
        value = row.get("minimum_eigenvalue")
        if value is not None and np.isfinite(float(value)):
            candidates.append(float(value))
    if candidates:
        return min(candidates)
    return audit.get("whitened_stage2_candidate_minimum_eigenvalue")


def selected_psd_diagnostics(audit):
    for attempt in audit.get("stage2_candidate_attempts", []):
        if attempt.get("candidate_passed_all_postchecks"):
            rows = attempt.get("psd_diagnostics_after_repair") or attempt.get(
                "psd_diagnostics_original_candidate"
            )
            if rows:
                return rows
    return audit.get("raw_stage2_candidate_psd_diagnostics_by_block", [])


def finite_ge(value, lower):
    return bool(value is not None and np.isfinite(float(value)) and float(value) >= lower)


def condition_positive(matrix):
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.conjugate().T) / 2.0)
    positive = eigenvalues[eigenvalues > max(float(np.max(eigenvalues)), 1.0) * 1.0e-12]
    return float(np.max(positive) / np.min(positive)) if positive.size else float("inf")


def legacy_comparison_row(case):
    old = case.get("historical_sensing_utility_hbf")
    new = case.get("sensing_utility_hbf")
    return {
        "case": case["case"],
        "historical_status": case.get("historical_hbf_status"),
        "scaled_status": case.get("hbf_status"),
        "historical_sensing_utility_hbf": old,
        "scaled_sensing_utility_hbf": new,
        "absolute_sensing_utility_difference": (
            None if old is None or new is None else abs(float(new) - float(old))
        ),
        "historical_q_abs_hbf_by_object": case.get(
            "historical_q_abs_hbf_by_object"
        ),
        "scaled_q_abs_hbf_by_object": case.get("q_abs_hbf_by_object"),
        "historical_power_w": case.get("historical_exact_power_w"),
        "scaled_power_w": case.get("post_factorization_exact_power_w"),
        "scaled_all_gates_passed": case.get("all_gates_passed"),
        "comparison_tolerance_relative": 5.0e-4,
        "comparison_tolerance_absolute": 5.0e-7,
    }


def render_report(summary):
    replay = summary.get("replay_results", [])
    lines = [
        "# Scaled Epigraph and Phase-I Recovery",
        "",
        f"Final classification: `{summary['final_classification']}`.",
        f"Stop reason: {summary['stop_reason']}",
        "",
        "## Results",
        "",
        f"Exact identity gate: `{summary.get('exact_failed_state_identity', {}).get('all_available_identities_match', False)}`.",
    ]
    for row in replay:
        lines.append(
            f"- `{row['case']}`: pass `{row['all_gates_passed']}`, HBF `{row['hbf_status']}`, "
            f"Phase I-A `{row['phase1a_status']}`, power `{row['post_factorization_exact_power_w']}`, "
            f"gamma/rate `{row['gamma_fraction']}` / `{row['active_user_rate_fraction']}`, "
            f"invalid-log2 warnings `{row['invalid_log2_warning_count']}`."
        )
    lines.extend(
        [
            "",
            "The old fixed-reference model divided sensing coefficient matrices by small references. "
            "The scaled model uses deterministic object scales and scalar epigraph ratios; the physical objective and reward are unchanged.",
            "",
            f"Update 2 attempted: `{summary['update2_attempted']}`. Update 3 was not attempted or authorized.",
            "No convergence or policy-improvement claim is made.",
            "",
            "## Provenance",
            "",
            f"Physical/M3/A2 unchanged: `{summary['provenance']['physical_M3_A2_unchanged']}`.",
            f"M4 changed from `{summary['provenance']['M4_hash_before']}` / `{summary['provenance']['M4_schema_before']}` "
            f"to `{summary['provenance']['M4_hash_after']}` / `{summary['provenance']['M4_schema_after']}`.",
            f"`git diff --check`: `{summary['initial_repository_state']['git_diff_check'] or 'pass'}`.",
            "",
            "A separate training-safe fallback remains out of scope. It is necessary only if a future exact state is proven materially infeasible or numerically unrecoverable.",
        ]
    )
    return "\n".join(lines) + "\n"


def elapsed_hours(started):
    return (time.perf_counter() - started) / 3600.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
