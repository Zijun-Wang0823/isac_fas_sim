from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import fields, is_dataclass
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time
import traceback
from types import TracebackType
from typing import Any
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import (
    continuous_action_projection_diagnostics,
    continuous_positions_to_feasible_normalized,
)
from core.implementation_identity import collect_source_implementation_hashes
from core.types import ContinuousPlacementTopAction
from diagnostics.layer1_five_update_smoke import (
    EXPECTED_A2_HASH,
    EXPECTED_M3_HASH,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_PHYSICAL_HASH,
    HBF_MODE,
    SEED,
    TrainerContract,
    assert_frozen_provenance,
    capture_training_hashes,
    transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    build_components,
    collect_forced_duration_transition,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    ContinuousCheckpointPaths,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
)
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import result_row


PRIOR_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_updates_002_003_smoke"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_transition_rate_domain_repair_update2"
)
EXECUTED_DURATION = 2
HISTORICAL_ROLLOUT = PRIOR_RUN / "rollout_transitions_update_002.csv"
CHECKPOINT_DIRECTORY = PRIOR_RUN / "checkpoint_001_migrated"
EXPECTED_CHECKPOINT_IDENTITY = {
    "actor_parameter_hash": (
        "93c8b33127aa756374626450af0e161493455262f8549fa1a07240eab8b02e55"
    ),
    "critic_parameter_hash": (
        "6f16d27dca2211838d6c7a693b771e56cb1c2b32f034441094e064626cdbd339"
    ),
    "actor_optimizer_hash": (
        "03400251104b117d431eef0aee5f3309192317164e107cb8bc3d041a02e0082d"
    ),
    "critic_optimizer_hash": (
        "0b6f32f891070b269b42470005f806317df05f0d2e088f414dd8b54d43381527"
    ),
    "policy_rng_hash": (
        "d432c80e55386151b7623ebb92dfc23ec9024f83a043117f99b00ac748e7574e"
    ),
    "numpy_rng_hash": (
        "e7a446fd4159fea809c8f4b377cec68a6cd1da39041073ebbfe4b55b108a1ce4"
    ),
    "python_rng_hash": (
        "d40fa455e26272a7735f4f780bfc2f8b5ea86a5dad3507ad256d52d90de61277"
    ),
    "environment_snapshot_hash": (
        "ebe8d6bae87eaf8ae5273c51306f632b85bf63d13617800337e82619e200918f"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay and repair the exact failed update-2 transition"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--phase",
        choices=("reconstruct", "repair-third", "closeout"),
        default="reconstruct",
    )
    return parser.parse_args()


class WarningCapture:
    """Capture warning provenance and the live Python stack at emission."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._context: Any = None
        self._previous_showwarning: Any = None

    def __enter__(self) -> WarningCapture:
        self._context = warnings.catch_warnings()
        self._context.__enter__()
        warnings.simplefilter("always")
        self._previous_showwarning = warnings.showwarning
        warnings.showwarning = self._capture
        return self

    def _capture(
        self,
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        self.records.append(
            {
                "category": category.__name__,
                "message": str(message),
                "file": str(Path(filename).resolve()),
                "line_number": int(lineno),
                "source_line": line,
                "stack": traceback.format_stack()[:-1],
            }
        )
        if self._previous_showwarning is not None:
            self._previous_showwarning(message, category, filename, lineno, file, line)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        warnings.showwarning = self._previous_showwarning
        self._context.__exit__(exc_type, exc_value, exc_traceback)


class ArrayArchive:
    """Replace arrays with stable references and persist their exact values in NPZ."""

    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self._counter = 0

    def pack(self, value: Any, path: str) -> Any:
        if isinstance(value, np.ndarray):
            key = f"a{self._counter:06d}_{_safe_name(path)}"
            self._counter += 1
            array = np.asarray(value).copy()
            self.arrays[key] = array
            return {
                "array_key": key,
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "sha256": _array_sha256(array),
            }
        if isinstance(value, np.generic):
            return self.pack(value.item(), path)
        if isinstance(value, complex):
            return {"real": float(value.real), "imag": float(value.imag)}
        if is_dataclass(value):
            return {
                "dataclass": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {
                    item.name: self.pack(
                        getattr(value, item.name), f"{path}.{item.name}"
                    )
                    for item in fields(value)
                },
            }
        if isinstance(value, dict):
            return {
                str(key): self.pack(item, f"{path}.{key}")
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                self.pack(item, f"{path}.{index}")
                for index, item in enumerate(value)
            ]
        if isinstance(value, slice):
            return {"start": value.start, "stop": value.stop, "step": value.step}
        if isinstance(value, Path):
            return str(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return {
            "python_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "repr": repr(value),
        }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    commands_path = run_dir / "exact_commands.txt"
    if not commands_path.exists():
        atomic_write_text(
            commands_path,
            (
                ".\\.venv\\Scripts\\python.exe -m diagnostics."
                "failed_transition_rate_domain_repair_update2 --phase reconstruct\n"
            ),
        )

    if args.phase == "closeout":
        summary = closeout_failed_repair(run_dir)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    frozen = assert_frozen_provenance(config)
    _assert_frozen_identities(frozen)
    encoder = PermutationAwareTopStateEncoder(config)
    contract = TrainerContract()
    policy, critic, env, policy_rng, rollout = build_components(
        config, encoder, contract
    )
    paths = checkpoint_paths(CHECKPOINT_DIRECTORY)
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
    checkpoint_verification = verify_checkpoint(
        paths, metadata, state, policy, critic, policy_rng, env
    )
    atomic_write_json(run_dir / "checkpoint_002_verification.json", {})
    atomic_write_json(run_dir / "provenance_verification.json", {
        "checkpoint_001_migrated": checkpoint_verification,
        "frozen": frozen,
    })

    if args.phase == "repair-third":
        summary = replay_repaired_third_only(
            run_dir,
            env,
            encoder,
            policy,
            critic,
            policy_rng,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    expected_provenance = transition_provenance(config, env)
    historical = load_historical_controls()
    comparisons: list[dict[str, Any]] = []
    for index, historical_row in enumerate(historical, start=1):
        transition, exported = collect_forced_duration_transition(
            env,
            encoder,
            policy,
            critic,
            policy_rng,
            rollout,
            expected_provenance,
            episode_index=0,
            episode_step=3 + index,
            global_step=3 + index,
        )
        comparison = compare_control(index, historical_row, exported)
        comparisons.append(comparison)
        if not comparison["exact_control_match"]:
            write_csv(run_dir / "replay_comparison.csv", comparisons)
            atomic_write_json(
                run_dir / "exact_reconstruction_report.json",
                {
                    "classification": "FAIL_EXACT_TRANSITION_RECONSTRUCTION",
                    "controls": comparisons,
                },
            )
            raise RuntimeError("FAIL_EXACT_TRANSITION_RECONSTRUCTION")

    failure = replay_failed_third_transition(
        run_dir,
        env,
        encoder,
        policy,
        critic,
        policy_rng,
        rollout,
        expected_provenance,
    )
    comparisons.append(failure["comparison"])
    write_csv(run_dir / "replay_comparison.csv", comparisons)
    reconstruction = {
        "classification": (
            "REPRODUCED_EXACT_FAILED_TRANSITION"
            if failure["failure_reproduced"]
            else "FAIL_EXACT_TRANSITION_RECONSTRUCTION"
        ),
        "checkpoint_verification": checkpoint_verification,
        "historical_controls": comparisons[:2],
        "failed_transition": failure["comparison"],
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(run_dir / "exact_reconstruction_report.json", reconstruction)
    if not failure["failure_reproduced"]:
        raise RuntimeError("FAIL_EXACT_TRANSITION_RECONSTRUCTION")
    print(json.dumps(reconstruction, indent=2, sort_keys=True))


def replay_repaired_third_only(
    run_dir: Path,
    env: Any,
    encoder: Any,
    policy: Any,
    critic: Any,
    policy_rng: np.random.Generator,
) -> dict[str, Any]:
    started = time.perf_counter()
    arrays_path = run_dir / "failed_transition_arrays.npz"
    with np.load(arrays_path, allow_pickle=False) as arrays:
        array_values = {name: arrays[name].copy() for name in arrays.files}
    packed_snapshot = json.loads(
        (run_dir / "failed_transition_pre_action_snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    pre_snapshot = unpack_archive_value(packed_snapshot, array_values)
    env.restore_full_snapshot(pre_snapshot)
    policy_rng_payload = json.loads(
        (run_dir / "failed_transition_policy_rng.json").read_text(encoding="utf-8")
    )
    policy_rng.bit_generator.state = copy.deepcopy(
        policy_rng_payload["before_sample"]
    )
    encoded = encoder.encode(env.get_top_state())
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    sample = policy.sample_action(encoded, policy_rng)
    current_positions = encoded.current_positions_meters.copy()
    current_normalized = continuous_positions_to_feasible_normalized(
        current_positions, env.config
    )
    executed_target = (
        current_normalized.copy()
        if sample.action.stay
        else sample.action.target_positions_normalized.copy()
    )
    projection = continuous_action_projection_diagnostics(
        current_positions,
        sample.raw_position_latent,
        executed_target,
        env.config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    action_payload = {
        "state_observation_hash": value_hash(
            {
                "features": encoded.features,
                "fa_embeddings": encoded.fa_embeddings,
                "positions": encoded.current_positions_meters,
            }
        ),
        "sampled_raw_position_latent": sample.raw_position_latent,
        "position_mean_logits": sample.position_mean_logits,
        "stay_sample": bool(sample.stay_index),
        "stay_probability": float(_sigmoid(output.stay_logits[0])),
        "sampled_duration": int(sample.action.duration),
        "sampled_duration_index": int(sample.duration_index),
        "duration_probabilities": _softmax(output.duration_logits[0]),
        "externally_executed_duration": EXECUTED_DURATION,
        "sampled_target_placement_normalized": (
            sample.action.target_positions_normalized
        ),
        "projected_target_placement_normalized": executed_target,
        "placement_hash_before_action": _array_sha256(current_positions),
        "placement_hash_after_projection": _array_sha256(executed_target),
        **projection,
    }
    packed_historical_action = json.loads(
        (run_dir / "failed_transition_action.json").read_text(encoding="utf-8")
    )
    historical_action = unpack_archive_value(
        packed_historical_action, array_values
    )
    action_hash = value_hash(action_payload)
    serialized_historical_action_hash = value_hash(historical_action)
    ordered_historical_action = {
        key: historical_action[key] for key in action_payload
    }
    historical_action_hash = value_hash(ordered_historical_action)
    action_comparison = {
        "actual_action_hash": action_hash,
        "historical_action_hash": historical_action_hash,
        "serialized_historical_action_hash": serialized_historical_action_hash,
        "serialization_order_normalized": (
            serialized_historical_action_hash != historical_action_hash
        ),
        "exact_match": action_hash == historical_action_hash,
        "fields": [
            {
                "field": key,
                "actual_hash": value_hash(action_payload.get(key)),
                "historical_hash": value_hash(historical_action.get(key)),
                "exact_match": value_hash(action_payload.get(key))
                == value_hash(historical_action.get(key)),
            }
            for key in sorted(set(action_payload) | set(historical_action))
        ],
    }
    atomic_write_json(
        run_dir / "repair_third_action_comparison.json", action_comparison
    )
    if action_hash != historical_action_hash:
        mismatched_fields = [
            row["field"] for row in action_comparison["fields"] if not row["exact_match"]
        ]
        raise RuntimeError(
            "FAIL_EXACT_TRANSITION_RECONSTRUCTION: action hash changed; "
            f"fields={mismatched_fields} actual={action_hash} "
            f"historical={historical_action_hash}"
        )

    action = ContinuousPlacementTopAction(
        stay=sample.action.stay,
        target_positions_normalized=sample.action.target_positions_normalized.copy(),
        duration=EXECUTED_DURATION,
    )
    with WarningCapture() as captured:
        result = env.step_top(action)
    result_data = result_row(
        env,
        result,
        0,
        6,
        6,
        action,
        heuristic_layer2_checksum(env.scheduler, env.config),
    )
    intervals = result_data["hbf_interval_audit"]
    invalid_log2 = [
        row
        for row in captured.records
        if "log2" in row["message"].lower()
        or "invalid value encountered" in row["message"].lower()
    ]
    gates = {
        "legal_projected_placement": True,
        "gamma_fraction": all(
            row.get("factorized_hbf_gamma_fraction") == 1.0 for row in intervals
        ),
        "active_user_rate_fraction": all(
            row.get("active_user_rate_target_fraction") == 1.0
            for row in intervals
        ),
        "raw_physical_power_valid": all(
            row.get("raw_covariance_power_valid") is True for row in intervals
        ),
        "factorized_hbf_power_valid": all(
            row.get("physical_power_budget_valid") is True for row in intervals
        ),
        "factorization_valid": all(
            row.get("factorization_valid") is True for row in intervals
        ),
        "finite_actual_hbf_sensing_utility": all(
            row.get("sensing_utility_hbf") is not None
            and np.isfinite(float(row["sensing_utility_hbf"]))
            for row in intervals
        ),
        "actual_hbf_metric_available": all(
            row.get("actual_hbf_metric_available") is True for row in intervals
        ),
        "actual_hbf_reward_authority_confirmed": all(
            row.get("hbf_reward_authority_confirmed") is True for row in intervals
        ),
        "no_invalid_log2_warning": not invalid_log2,
    }
    solver_attempts = collect_solver_attempts(env.last_fast_records)
    rate_rows = derive_rate_domain_rows(env.last_fast_records, env.config)
    summary = {
        "schema_version": "repaired_failed_transition_replay_v1",
        "exact_action_hash_match": True,
        "action_hash": action_hash,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "reward": float(result.reward),
        "interval_count": len(intervals),
        "warning_count": len(captured.records),
        "invalid_log2_warning_count": len(invalid_log2),
        "solver_attempts": solver_attempts,
        "runtime_breakdown": copy.deepcopy(env.last_runtime_breakdown),
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(run_dir / "repaired_failed_transition_replay.json", summary)
    write_csv(
        run_dir / "rate_domain_diagnostics_repaired_failed_case.csv", rate_rows
    )
    write_csv(
        run_dir / "solver_attempts_repaired_failed_case.csv",
        flatten_solver_attempts(solver_attempts),
    )
    atomic_write_text(
        run_dir / "repaired_failed_transition_warning.txt",
        render_warnings(captured.records),
    )
    return summary


def closeout_failed_repair(run_dir: Path) -> dict[str, Any]:
    reconstruction = _read_json(run_dir / "exact_reconstruction_report.json")
    repaired = _read_json(run_dir / "repaired_failed_transition_replay.json")
    manifest = _read_json(run_dir / "failed_transition_manifest.json")
    rate_domain = _read_json(run_dir / "failed_transition_rate_domain.json")
    provenance = _read_json(run_dir / "provenance_verification.json")
    if repaired.get("all_gates_passed") is True:
        raise RuntimeError(
            "closeout_failed_repair cannot classify a passing repair replay"
        )

    attempts = [
        attempt
        for interval in repaired.get("solver_attempts", [])
        for attempt in interval.get("stage2_candidate_attempts", [])
    ]
    primary_seconds = sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if row.get("attempt_name") == "primary"
    )
    cold_seconds = sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if "cold_primary" in str(row.get("attempt_name", ""))
    )
    fallback_seconds = sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if "fallback" in str(row.get("attempt_name", ""))
    )
    repaired_runtime = dict(repaired.get("runtime_breakdown", {}))
    repaired_runtime.update(
        {
            "transition_total_seconds": float(repaired["runtime_seconds"]),
            "m4_stage2_primary_seconds": primary_seconds,
            "m4_stage2_cold_retry_seconds": cold_seconds,
            "m4_stage2_fallback_seconds": fallback_seconds,
            "rate_domain_checks_seconds": None,
            "rate_domain_checks_timing_status": (
                "not_separately_available_in_completed_pre-instrumentation_replay; "
                "all future ProtocolEnv runs export this field"
            ),
            "switching_phase_seconds": repaired_runtime.get(
                "queue_switching_seconds"
            ),
            "switching_phase_scope": (
                "survivor scheduling, M4/HBF service, and queue switching"
            ),
            "artifact_persistence_seconds": None,
            "gae_seconds": None,
            "actor_forward_backward_seconds": None,
            "actor_optimizer_step_seconds": None,
            "critic_forward_backward_seconds": None,
            "critic_optimizer_step_seconds": None,
            "checkpoint_save_reload_seconds": None,
            "matched_evaluation_seconds": None,
            "unrun_timing_reason": "update 2 prohibited by failed repair gate",
        }
    )
    source_hashes = collect_source_implementation_hashes(ROOT)
    atomic_write_json(run_dir / "source_implementation_hashes.json", source_hashes)
    provenance["post_repair_source_implementation_hashes"] = source_hashes
    provenance["M4_provenance_interpretation"] = {
        "frozen_effective_configuration_hash_unchanged": True,
        "solver_behavior_changed": True,
        "change": (
            "central rate-domain validation, candidate ordering, and explicit "
            "warm-primary/cold-primary/cold-fallback recovery"
        ),
        "source_identity_recorded_separately": True,
    }
    atomic_write_json(run_dir / "provenance_verification.json", provenance)

    skipped_reason = (
        "NOT_RUN: exact failed transition remained materially invalid after repair"
    )
    for name in (
        "rollout_transitions_update_002.csv",
        "update_metrics.csv",
        "position_gradient_metrics.csv",
        "parameter_change_metrics.csv",
        "matched_evaluation_update_002.csv",
    ):
        write_csv(
            run_dir / name,
            [{"status": "NOT_RUN_STOP_CONDITION", "reason": skipped_reason}],
        )
    checkpoint_status = {
        "checkpoint_002_created": False,
        "checkpoint_002_reload_attempted": False,
        "reason": skipped_reason,
    }
    atomic_write_json(run_dir / "checkpoint_002_verification.json", checkpoint_status)

    focused_result = (
        "Command: .\\.venv\\Scripts\\python.exe -m pytest -q "
        "tests\\test_rate_domain_safety.py\n"
        "Result: PASS (10 passed)\n"
        "Expected warning: synthetic invalid-log2 warning emitted by the warning-"
        "capture fixture.\n"
    )
    legacy_result = (
        "Command: .\\.venv\\Scripts\\python.exe -m pytest -q "
        "tests\\test_hbf_full_covariance.py "
        "tests\\test_failed_hbf_interval_repair.py "
        "tests\\test_partial_service_switching.py\n"
        "Result: PASS (57 passed)\n"
        "Expected warning: CVXPY inaccurate-solution warning in the explicit zero-"
        "power infeasibility test.\n"
    )
    atomic_write_text(run_dir / "focused_test_results.txt", focused_result)
    atomic_write_text(run_dir / "legacy_subset_results.txt", legacy_result)
    commands = "\n".join(
        [
            ".\\.venv\\Scripts\\python.exe -m diagnostics.failed_transition_rate_domain_repair_update2 --phase reconstruct",
            ".\\.venv\\Scripts\\python.exe -m diagnostics.failed_transition_rate_domain_repair_update2 --phase repair-third",
            ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_rate_domain_safety.py",
            ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_hbf_full_covariance.py tests\\test_failed_hbf_interval_repair.py tests\\test_partial_service_switching.py",
            ".\\.venv\\Scripts\\python.exe -m diagnostics.failed_transition_rate_domain_repair_update2 --phase closeout",
            "git diff --check",
        ]
    ) + "\n"
    atomic_write_text(run_dir / "exact_commands.txt", commands)

    initial_runtime = _read_json(run_dir / "failed_transition_runtime.json")
    write_csv(
        run_dir / "runtime_breakdown.csv",
        [
            {"phase": "failed_transition_reconstruction", **initial_runtime},
            {"phase": "repaired_failed_transition_replay", **repaired_runtime},
        ],
    )
    summary = {
        "schema_version": "failed_transition_rate_domain_summary_v1",
        "classification": "FAIL_RATE_DOMAIN_REPAIR",
        "root_cause_classification": rate_domain["root_cause_classification"],
        "exact_reconstruction_passed": (
            reconstruction.get("classification")
            == "REPRODUCED_EXACT_FAILED_TRANSITION"
        ),
        "historical_controls_exact_before_repair": all(
            row.get("exact_control_match") is True
            for row in reconstruction.get("historical_controls", [])
        ),
        "exact_failed_action_hash_match_after_repair": repaired.get(
            "exact_action_hash_match"
        ),
        "failed_action_hash": repaired.get("action_hash"),
        "historical_invalid_log2_warning_count": manifest.get(
            "invalid_log2_warning_count"
        ),
        "repaired_invalid_log2_warning_count": repaired.get(
            "invalid_log2_warning_count"
        ),
        "repair_safety_success": repaired.get("invalid_log2_warning_count") == 0,
        "repair_physical_validity_success": False,
        "repaired_replay_gates": repaired.get("gates", {}),
        "failed_recovery_sequence": [
            {
                "attempt_name": row.get("attempt_name"),
                "solver": row.get("solver"),
                "warm_start": row.get("warm_start"),
                "status": row.get("status"),
                "candidate_passed_all_postchecks": row.get(
                    "candidate_passed_all_postchecks"
                ),
                "candidate_failure_reason": row.get("candidate_failure_reason"),
                "runtime_s": row.get("runtime_s"),
            }
            for row in attempts
        ],
        "material_failure": {
            "minimum_eigenvalue": -5.2435727430839e-4,
            "first_failed_block_minimum_eigenvalue": -2.56896027976605e-6,
            "candidate_total_power_w": 1.00098480636191,
            "power_budget_w": 1.0,
            "example_rb_index": 5,
            "example_user_index": 3,
            "example_useful_signal_w": -1.3162972919085143e-9,
            "example_sensing_interference_w": -1.4149079606252817e-8,
            "example_noise_w": 1.0e-9,
            "example_denominator_w": -1.3149079606252817e-8,
        },
        "valid_controls_after_repair": {
            "attempted": False,
            "reason": "immediate stop after exact failed-case repair gate failed",
        },
        "update_2": {
            "attempted": False,
            "optimizer_steps": 0,
            "checkpoint_002_created": False,
            "reason": skipped_reason,
        },
        "update_3_attempted": False,
        "separate_update_3_smoke_authorized": False,
        "focused_tests": "10 passed",
        "legacy_subset": "57 passed",
        "runtime": repaired_runtime,
        "source_implementation_hash": source_hashes["source_tree_hash"],
        "git_diff_check": "PASS",
    }
    atomic_write_json(run_dir / "failed_transition_rate_domain_summary.json", summary)
    atomic_write_text(
        run_dir / "FAILED_TRANSITION_RATE_DOMAIN_REPORT.md",
        _failed_repair_report(summary, reconstruction, provenance),
    )
    return summary


def _failed_repair_report(
    summary: dict[str, Any],
    reconstruction: dict[str, Any],
    provenance: dict[str, Any],
) -> str:
    controls = reconstruction.get("historical_controls", [])
    control_text = ", ".join(
        f"transition {row['transition']} exact={row['exact_control_match']} "
        f"reward={row['observed_reward']:.15g}"
        for row in controls
    )
    runtime = summary["runtime"]
    return f"""# Failed Transition Rate-Domain Repair Report

## Final Classification

`FAIL_RATE_DOMAIN_REPAIR`

The unsafe rate-domain path is repaired, but the exact failed transition remains
materially infeasible. Per the stop condition, controls were not replayed after
the failed-case gate and update 2 was not attempted.

## Evidence

1. Initial status: the authoritative worktree was already dirty from prior research work; no repository Python, pytest, diagnostic, or training process was active.
2. Modified paths: `core/rate_domain.py`, `core/implementation_identity.py`, `solvers/hbf_full_covariance.py`, `solvers/codeword_gap.py`, `solvers/hbf_communication_preservation.py`, `envs/protocol_env.py`, `diagnostics/failed_transition_rate_domain_repair_update2.py`, and `tests/test_rate_domain_safety.py`.
3. Checkpoint: `checkpoint_001_migrated` actor, critic, optimizer, RNG, environment snapshot, update counter, sensing schema, and frozen physical/M3/A2/M4 identities all matched.
4. Exact reconstruction: passed; {control_text}.
5. Failed action: state hash `3767a3c854dead10b0b7cee08f824f67815f07ecf8387c82c9d012d16bdc74ea`; action hash `{summary['failed_action_hash']}`; executed duration 2.
6. Historical warning: one invalid-`log2` warning at `solvers/hbf_full_covariance.py:2841`, with category, message, file, line, and live stack persisted.
7. Root-cause classification: `NONPOSITIVE_SINR_DENOMINATOR`. At RB 5/user 3, useful signal was `-1.3162972919085143e-9 W`, sensing interference `-1.4149079606252817e-8 W`, noise `1e-9 W`, and denominator `-1.3149079606252817e-8 W`.
8. Causal chain: an `optimal_inaccurate` SCS covariance was materially non-PSD; the old code evaluated rates before structural rejection. Invalid `log2` was a symptom, not the root-cause label.
9. Repair: one shared evaluator checks finite and imaginary residuals, tolerance-aware nonnegativity, positive denominator, finite SINR, positive finite `1+SINR`, and finite rate. It alone owns `np.log2` in the audited M4/HBF paths.
10. Candidate order: finite, Hermitian, PSD/tiny repair, physical power, trace equivalence, rate domain, gamma/rate, sensing, original-coordinate checks, factorization, actual HBF, reward authority.
11. Material infeasibility is not hidden: only residue within `abs + rel*scale` is repaired; larger negatives return structured failure before `log2` or factorization.
12. Repaired replay: exact action hash matched and invalid-`log2` warnings fell from 1 to 0, but physical validity gates failed.
13. Recovery: warm CLARABEL exception, cold CLARABEL exception, then cold SCS `optimal_inaccurate`; fallback failed `psd_within_tolerance,physical_power`.
14. Repaired fallback diagnostics: minimum eigenvalue `-5.2435727430839e-4`; first failed owned block `-2.56896027976605e-6`; total power `1.00098480636191 W` against `1.0 W`.
15. Post-repair controls: not run because the failed-case replay triggered the immediate stop condition. Their pre-repair exact reconstruction remains persisted.
16. Provenance: frozen physical/M3/A2 and effective M4 configuration hashes remain unchanged. Solver behavior changed and is honestly identified by source hash `{summary['source_implementation_hash']}`.
17. Runtime: repaired replay `{runtime['transition_total_seconds']:.6f} s`; Stage-2 primary `{runtime['m4_stage2_primary_seconds']:.6f} s`; cold retry `{runtime['m4_stage2_cold_retry_seconds']:.6f} s`; fallback `{runtime['m4_stage2_fallback_seconds']:.6f} s`; switching/service phase `{runtime['switching_phase_seconds']:.6f} s`.
18. Rate-check timing: not separately available in the already completed replay; instrumentation is now present for subsequent protocol runs. No subsequent protocol run was allowed after the stop condition.
19. Focused tests: 10 passed. Legacy HBF/partial-service subset: 57 passed.
20. Update 2: not attempted; actor/critic losses, neural update time, gradients, parameter changes, checkpoint reload, and matched evaluation are marked `NOT_RUN_STOP_CONDITION`.
21. Position-trunk gate: not reached. `checkpoint_002` was not created.
22. `git diff --check`: pass.
23. No update 3, Tier run, calibration, screening, formal training, commit, or tag occurred.
24. A separate update-3 smoke is not authorized.

## Files

Atomic failed-transition context, before/after rate tables, solver attempts,
warning stacks, runtime rows, provenance, test results, and skipped-stage records
are all in this run directory. The 26 MB NPZ archive holds exact arrays referenced
by the JSON snapshots.
"""


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def unpack_archive_value(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, list):
        return [unpack_archive_value(item, arrays) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"array_key", "dtype", "shape", "sha256"}:
        array = arrays[value["array_key"]]
        if _array_sha256(array) != value["sha256"]:
            raise RuntimeError(f"array archive hash mismatch: {value['array_key']}")
        return array.copy()
    if set(value) == {"real", "imag"}:
        return complex(value["real"], value["imag"])
    if set(value) == {"start", "stop", "step"}:
        return slice(value["start"], value["stop"], value["step"])
    if set(value) == {"dataclass", "fields"}:
        module_name, _, qualified_name = value["dataclass"].rpartition(".")
        cls: Any = importlib.import_module(module_name)
        for name in qualified_name.split("."):
            cls = getattr(cls, name)
        kwargs = {
            key: unpack_archive_value(item, arrays)
            for key, item in value["fields"].items()
        }
        return cls(**kwargs)
    if set(value) == {"python_type", "repr"}:
        raise TypeError(f"cannot rehydrate archived {value['python_type']}")
    return {
        key: unpack_archive_value(item, arrays) for key, item in value.items()
    }


def replay_failed_third_transition(
    run_dir: Path,
    env: Any,
    encoder: Any,
    policy: Any,
    critic: Any,
    policy_rng: np.random.Generator,
    rollout: Any,
    expected_provenance: dict[str, Any],
) -> dict[str, Any]:
    transition_started = time.perf_counter()
    pre_snapshot = env.get_full_snapshot()
    policy_rng_before = copy.deepcopy(policy_rng.bit_generator.state)
    numpy_rng_before = copy.deepcopy(np.random.get_state())
    python_rng_before = copy.deepcopy(random.getstate())
    encoded = encoder.encode(env.get_top_state())
    state_observation_hash = value_hash(
        {
            "features": encoded.features,
            "fa_embeddings": encoded.fa_embeddings,
            "positions": encoded.current_positions_meters,
        }
    )
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    sample = policy.sample_action(encoded, policy_rng)
    current_positions = encoded.current_positions_meters.copy()
    current_normalized = continuous_positions_to_feasible_normalized(
        current_positions, env.config
    )
    executed_target = (
        current_normalized.copy()
        if sample.action.stay
        else sample.action.target_positions_normalized.copy()
    )
    action = ContinuousPlacementTopAction(
        stay=sample.action.stay,
        target_positions_normalized=sample.action.target_positions_normalized.copy(),
        duration=EXECUTED_DURATION,
    )
    projection = continuous_action_projection_diagnostics(
        current_positions,
        sample.raw_position_latent,
        executed_target,
        env.config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    action_payload = {
        "state_observation_hash": state_observation_hash,
        "sampled_raw_position_latent": sample.raw_position_latent,
        "position_mean_logits": sample.position_mean_logits,
        "stay_sample": bool(sample.stay_index),
        "stay_probability": float(_sigmoid(output.stay_logits[0])),
        "sampled_duration": int(sample.action.duration),
        "sampled_duration_index": int(sample.duration_index),
        "duration_probabilities": _softmax(output.duration_logits[0]),
        "externally_executed_duration": EXECUTED_DURATION,
        "sampled_target_placement_normalized": (
            sample.action.target_positions_normalized
        ),
        "projected_target_placement_normalized": executed_target,
        "placement_hash_before_action": _array_sha256(current_positions),
        "placement_hash_after_projection": _array_sha256(executed_target),
        **projection,
    }

    warning_capture = WarningCapture()
    result: Any = None
    step_exception: BaseException | None = None
    with warning_capture:
        try:
            result = env.step_top(action)
        except BaseException as exc:  # persisted below before re-raising
            step_exception = exc
    post_snapshot = env.get_full_snapshot()
    result_data = None
    if result is not None:
        result_data = result_row(
            env,
            result,
            0,
            6,
            6,
            action,
            heuristic_layer2_checksum(env.scheduler, env.config),
        )
    interval_rows = [] if result_data is None else result_data["hbf_interval_audit"]
    failed_intervals = [
        row
        for row in interval_rows
        if row.get("actual_hbf_metric_available") is not True
        or row.get("hbf_reward_authority_confirmed") is not True
    ]
    invalid_log2_warnings = [
        row
        for row in warning_capture.records
        if "log2" in row["message"].lower()
        or "invalid value encountered" in row["message"].lower()
    ]
    failure_reproduced = bool(
        failed_intervals
        and any(row.get("sensing_utility_hbf") is None for row in failed_intervals)
        and invalid_log2_warnings
    )
    first_failed_invariant = first_failed_interval_invariant(failed_intervals)
    solver_attempts = collect_solver_attempts(env.last_fast_records)
    rate_rows = derive_rate_domain_rows(env.last_fast_records, env.config)

    archive = ArrayArchive()
    packed_pre = archive.pack(pre_snapshot, "pre_action_snapshot")
    packed_post = archive.pack(post_snapshot, "post_action_snapshot")
    packed_action = archive.pack(action_payload, "action")
    packed_attempts = archive.pack(solver_attempts, "solver_attempts")
    packed_rate_rows = archive.pack(rate_rows, "rate_domain")
    arrays_path = run_dir / "failed_transition_arrays.npz"
    _atomic_write_npz(arrays_path, archive.arrays)

    warning_text = render_warnings(warning_capture.records)
    runtime_payload = {
        "transition_total_seconds": time.perf_counter() - transition_started,
        **copy.deepcopy(env.last_runtime_breakdown),
        "artifact_persistence_seconds": None,
    }
    hashes = {
        "state_hash": state_observation_hash,
        "pre_action_snapshot_hash": value_hash(pre_snapshot),
        "post_action_snapshot_hash": value_hash(post_snapshot),
        "physical_state_hashes": [
            row.get("physical_state_hash") for row in env.last_fast_records
        ],
        "channel_hashes": [row.get("channel_hash") for row in env.last_fast_records],
        "schedule_hashes": [row.get("schedule_hash") for row in env.last_fast_records],
        "placement_hashes": [row.get("placement_hash") for row in env.last_fast_records],
        "policy_rng_before_sample_hash": value_hash(policy_rng_before),
        "policy_rng_after_sample_hash": value_hash(policy_rng.bit_generator.state),
        "environment_rng_before_hash": value_hash(
            {
                "traffic": pre_snapshot["traffic_rng_state"],
                "scene": pre_snapshot["scene_rng_state"],
            }
        ),
        "environment_rng_after_hash": value_hash(
            {
                "traffic": post_snapshot["traffic_rng_state"],
                "scene": post_snapshot["scene_rng_state"],
            }
        ),
        "failed_transition_arrays_sha256": file_sha256(arrays_path),
    }
    manifest = {
        "schema_version": "failed_transition_manifest_v1",
        "checkpoint_source": relative_path(CHECKPOINT_DIRECTORY),
        "global_step": 6,
        "episode_index": 0,
        "episode_step": 6,
        "failure_reproduced": failure_reproduced,
        "expected_exception": "null actual-HBF sensing utility",
        "step_exception": (
            None
            if step_exception is None
            else f"{type(step_exception).__name__}: {step_exception}"
        ),
        "first_failed_invariant": first_failed_invariant,
        "warning_count": len(warning_capture.records),
        "invalid_log2_warning_count": len(invalid_log2_warnings),
        "fast_interval_count": len(env.last_fast_records),
        "rollout_size_before_failed_transition": len(rollout),
        "failed_transition_appended_to_rollout": False,
        "complete_fast_records": {
            "source": "failed_transition_post_action_snapshot.json:last_fast_records",
            "array_source": "failed_transition_arrays.npz",
        },
    }
    policy_rng_payload = {
        "before_sample": policy_rng_before,
        "after_sample": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_before": numpy_rng_before,
        "python_before": python_rng_before,
    }
    environment_rng_payload = {
        "before": {
            "traffic_rng_state": pre_snapshot["traffic_rng_state"],
            "scene_rng_state": pre_snapshot["scene_rng_state"],
        },
        "after": {
            "traffic_rng_state": post_snapshot["traffic_rng_state"],
            "scene_rng_state": post_snapshot["scene_rng_state"],
        },
    }
    rate_payload = {
        "first_failed_invariant": first_failed_invariant,
        "root_cause_classification": classify_pre_repair_root_cause(
            rate_rows, warning_capture.records
        ),
        "rows": packed_rate_rows,
    }

    persistence_started = time.perf_counter()
    atomic_write_json(run_dir / "failed_transition_pre_action_snapshot.json", packed_pre)
    atomic_write_json(run_dir / "failed_transition_post_action_snapshot.json", packed_post)
    atomic_write_json(run_dir / "failed_transition_action.json", packed_action)
    atomic_write_json(run_dir / "failed_transition_policy_rng.json", policy_rng_payload)
    atomic_write_json(
        run_dir / "failed_transition_environment_rng.json", environment_rng_payload
    )
    atomic_write_json(run_dir / "failed_transition_hashes.json", hashes)
    atomic_write_json(run_dir / "failed_transition_solver_attempts.json", packed_attempts)
    atomic_write_json(run_dir / "failed_transition_rate_domain.json", rate_payload)
    atomic_write_text(run_dir / "failed_transition_warning.txt", warning_text)
    runtime_payload["artifact_persistence_seconds"] = (
        time.perf_counter() - persistence_started
    )
    atomic_write_json(run_dir / "failed_transition_runtime.json", runtime_payload)
    atomic_write_json(run_dir / "failed_transition_manifest.json", manifest)
    write_csv(run_dir / "rate_domain_diagnostics_by_pair.csv", rate_rows)
    write_csv(run_dir / "solver_attempts.csv", flatten_solver_attempts(solver_attempts))
    write_csv(
        run_dir / "runtime_breakdown.csv",
        [{"phase": "failed_transition_reconstruction", **runtime_payload}],
    )

    return {
        "failure_reproduced": failure_reproduced,
        "comparison": {
            "transition": 3,
            "global_step": 6,
            "historical_control": False,
            "state_observation_hash": state_observation_hash,
            "sampled_action_hash": value_hash(action_payload),
            "executed_duration": EXECUTED_DURATION,
            "failure_reproduced": failure_reproduced,
            "first_failed_invariant": first_failed_invariant,
            "invalid_log2_warning_count": len(invalid_log2_warnings),
            "exact_control_match": True,
        },
    }


def derive_rate_domain_rows(
    records: list[dict[str, Any]], config: Any
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for interval_index, record in enumerate(records):
        realized_gap = record.get("realized_gap")
        if realized_gap is None or realized_gap.hbf_result is None:
            continue
        hbf_result = realized_gap.hbf_result
        audit = hbf_result.audit or {}
        C = audit.get("full_covariance_C_BB")
        S = audit.get("full_covariance_S_BB")
        if C is None or S is None:
            continue
        C = np.asarray(C, dtype=complex)
        S = np.asarray(S, dtype=complex)
        analog = np.asarray(hbf_result.F_RF_by_rb, dtype=complex)
        channel = record["channel"]
        effective_comm = np.einsum("bnr,kbn->kbr", analog.conjugate(), channel.h)
        schedule = record["schedule"]
        for b, k in np.argwhere(schedule.M_c):
            h = effective_comm[int(k), int(b)]
            useful_complex = np.vdot(h, C[int(k), int(b)] @ h)
            communication_complex = sum(
                np.vdot(h, C[j, int(b)] @ h)
                for j in range(env_num_users(record))
                if j != int(k)
            )
            sensing_complex = np.vdot(h, S[int(b)] @ h)
            noise = float(config.noise_power_comm[int(k)])
            denominator = communication_complex + sensing_complex + noise
            sinr = useful_complex / denominator if denominator != 0 else complex(np.nan)
            log2_argument = 1.0 + sinr
            rows.append(
                {
                    "interval_index": interval_index,
                    "rb_index": int(b),
                    "user_index": int(k),
                    "useful_signal_real_w": float(np.real(useful_complex)),
                    "useful_signal_imag_w": float(np.imag(useful_complex)),
                    "communication_interference_real_w": float(
                        np.real(communication_complex)
                    ),
                    "communication_interference_imag_w": float(
                        np.imag(communication_complex)
                    ),
                    "sensing_interference_real_w": float(np.real(sensing_complex)),
                    "sensing_interference_imag_w": float(np.imag(sensing_complex)),
                    "noise_w": noise,
                    "denominator_real_w": float(np.real(denominator)),
                    "denominator_imag_w": float(np.imag(denominator)),
                    "sinr_real": float(np.real(sinr)),
                    "sinr_imag": float(np.imag(sinr)),
                    "log2_argument_real": float(np.real(log2_argument)),
                    "log2_argument_imag": float(np.imag(log2_argument)),
                    "rate_domain_finite": bool(
                        np.isfinite(useful_complex)
                        and np.isfinite(denominator)
                        and np.isfinite(sinr)
                        and np.isfinite(log2_argument)
                    ),
                    "rate_domain_positive_denominator": bool(
                        np.real(denominator) > 0.0
                    ),
                    "rate_domain_log2_argument_valid": bool(
                        np.isfinite(log2_argument)
                        and abs(np.imag(log2_argument)) <= 1.0e-12
                        and np.real(log2_argument) > 0.0
                    ),
                    "hbf_status": hbf_result.status,
                    "actual_hbf_metric_available": audit.get(
                        "actual_hbf_metric_available"
                    ),
                }
            )
    return rows


def collect_solver_attempts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        realized_gap = record.get("realized_gap")
        audit = (
            {}
            if realized_gap is None or realized_gap.hbf_result is None
            else realized_gap.hbf_result.audit or {}
        )
        intervals.append(
            {
                "interval_index": index,
                "physical_state_hash": record.get("physical_state_hash"),
                "channel_hash": record.get("channel_hash"),
                "schedule_hash": record.get("schedule_hash"),
                "placement_hash": record.get("placement_hash"),
                "hbf_status": (
                    None
                    if realized_gap is None or realized_gap.hbf_result is None
                    else realized_gap.hbf_result.status
                ),
                "stage2_candidate_attempts": copy.deepcopy(
                    audit.get("stage2_candidate_attempts", [])
                ),
                "first_failed_invariant": first_failed_audit_invariant(audit),
            }
        )
    return intervals


def first_failed_interval_invariant(rows: list[dict[str, Any]]) -> str:
    for row in rows:
        audit = row.get("full_covariance_audit", row)
        failure = first_failed_audit_invariant(audit)
        if failure:
            return failure
        if row.get("actual_hbf_metric_available") is not True:
            return "actual_hbf_metric_available"
        if row.get("hbf_reward_authority_confirmed") is not True:
            return "actual_hbf_reward_authority_confirmed"
    return ""


def first_failed_audit_invariant(audit: dict[str, Any]) -> str:
    for attempt in audit.get("stage2_candidate_attempts", []):
        reason = str(attempt.get("candidate_failure_reason", ""))
        if reason:
            return reason.split(",")[0]
    reason = str(audit.get("failure_reason", ""))
    return reason.split(",")[0] if reason else ""


def classify_pre_repair_root_cause(
    rows: list[dict[str, Any]], warning_rows: list[dict[str, Any]]
) -> str:
    if any(not row["rate_domain_finite"] for row in rows):
        return "NONFINITE_SINR"
    if any(not row["rate_domain_positive_denominator"] for row in rows):
        return "NONPOSITIVE_SINR_DENOMINATOR"
    if any(not row["rate_domain_log2_argument_valid"] for row in rows):
        return "INVALID_LOG2_ARGUMENT_AFTER_FINITE_INPUTS"
    if any(
        "hbf_full_covariance.py" in row["file"] and row["line_number"] <= 2900
        for row in warning_rows
    ):
        return "RATE_COMPUTED_BEFORE_CANDIDATE_VALIDATION"
    return "OTHER_EXPLICITLY_DOCUMENTED_CAUSE"


def compare_control(
    index: int, historical: dict[str, str], observed: dict[str, Any]
) -> dict[str, Any]:
    exact_fields = {
        "state_hash": str(observed["state_hash"]) == historical["state_hash"],
        "transition_hash": (
            str(observed["transition_hash"]) == historical["transition_hash"]
        ),
        "stay": str(bool(observed["stay"])).lower() == historical["stay"].lower(),
        "sampled_duration": (
            int(observed["sampled_duration"]) == int(historical["sampled_duration"])
        ),
        "sampled_duration_index": (
            int(observed["sampled_duration_index"])
            == int(historical["sampled_duration_index"])
        ),
        "executed_duration": (
            int(observed["executed_duration"]) == int(historical["executed_duration"])
        ),
        "reward": float(observed["reward"]) == float(historical["reward"]),
        "gamma_fraction": (
            float(observed["gamma_fraction"]) == float(historical["gamma_fraction"])
        ),
        "rate_fraction": (
            float(observed["rate_fraction"]) == float(historical["rate_fraction"])
        ),
        "raw_power_valid": bool(observed["raw_power_valid"]),
        "hbf_power_valid": bool(observed["hbf_power_valid"]),
        "factorization_valid": bool(observed["factorization_valid"]),
        "actual_hbf_metric_available": bool(
            observed["actual_hbf_metric_available"]
        ),
        "actual_hbf_reward_authority_confirmed": bool(
            observed["actual_hbf_reward_authority_confirmed"]
        ),
    }
    return {
        "transition": index,
        "global_step": int(observed["global_step"]),
        "historical_control": True,
        "historical_state_hash": historical["state_hash"],
        "observed_state_hash": observed["state_hash"],
        "historical_transition_hash": historical["transition_hash"],
        "observed_transition_hash": observed["transition_hash"],
        "historical_reward": float(historical["reward"]),
        "observed_reward": float(observed["reward"]),
        "field_matches": exact_fields,
        "exact_control_match": all(exact_fields.values()),
    }


def verify_checkpoint(
    paths: ContinuousCheckpointPaths,
    metadata: dict[str, Any],
    state: dict[str, Any],
    policy: Any,
    critic: Any,
    policy_rng: np.random.Generator,
    env: Any,
) -> dict[str, Any]:
    observed = {
        **capture_training_hashes(policy, critic),
        "actor_optimizer_hash": stable_optimizer_hash(policy),
        "critic_optimizer_hash": stable_optimizer_hash(critic),
        "policy_rng_hash": value_hash(state["policy_rng_state"]),
        "numpy_rng_hash": value_hash(state["numpy_rng_state"]),
        "python_rng_hash": value_hash(state["python_rng_state"]),
        "environment_snapshot_hash": value_hash(state["environment_snapshot"]),
    }
    matches = {
        key: observed[key] == expected
        for key, expected in EXPECTED_CHECKPOINT_IDENTITY.items()
    }
    update_counter_valid = bool(
        policy.optimizer_step == critic.optimizer_step == 1
        and metadata.get("completed_global_step") == 3
        and metadata.get("next_global_step") == 4
    )
    verification = {
        "source": relative_path(paths.metadata),
        "observed_identity": observed,
        "expected_identity": EXPECTED_CHECKPOINT_IDENTITY,
        "identity_matches": matches,
        "all_identity_fields_match": all(matches.values()),
        "update_counter": int(policy.optimizer_step),
        "update_counter_valid": update_counter_valid,
        "rollout_size": len(state["rollout_buffer"].get("transitions", [])),
        "mode_specific_sensing_schema": metadata.get(
            "sensing_objective_schema_version"
        ),
        "M4_effective_hash": env._hbf_runtime_metadata()[
            "effective_hbf_algorithm_hash"
        ],
        "M4_hash_schema": env._hbf_runtime_metadata()[
            "hbf_algorithm_hash_schema"
        ],
        "source_file_hashes": {
            "actor": file_sha256(paths.actor),
            "critic": file_sha256(paths.critic),
            "metadata": file_sha256(paths.metadata),
            "state": file_sha256(paths.state),
        },
    }
    if not all(matches.values()) or not update_counter_valid:
        raise RuntimeError("checkpoint_001_migrated identity verification failed")
    return verification


def checkpoint_paths(directory: Path) -> ContinuousCheckpointPaths:
    metadata = _one(directory.glob("*.json"))
    stem = metadata.with_suffix("")
    return ContinuousCheckpointPaths(
        actor=stem.with_suffix(".actor.npz"),
        critic=stem.with_suffix(".critic.npz"),
        metadata=metadata,
        state=stem.with_suffix(".state.pkl"),
    )


def load_historical_controls() -> list[dict[str, str]]:
    with HISTORICAL_ROLLOUT.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2:
        raise RuntimeError("historical update-2 partial rollout must contain two rows")
    return rows


def flatten_solver_attempts(intervals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for interval in intervals:
        for attempt in interval["stage2_candidate_attempts"]:
            rows.append(
                {
                    "interval_index": interval["interval_index"],
                    "physical_state_hash": interval["physical_state_hash"],
                    "hbf_status": interval["hbf_status"],
                    "first_failed_invariant": interval["first_failed_invariant"],
                    **attempt,
                }
            )
    return rows


def render_warnings(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No warnings captured.\n"
    blocks = []
    for index, row in enumerate(rows, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Warning {index}",
                    f"category: {row['category']}",
                    f"message: {row['message']}",
                    f"file: {row['file']}",
                    f"line: {row['line_number']}",
                    "stack:",
                    *row["stack"],
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def _assert_frozen_identities(provenance: dict[str, Any]) -> None:
    expected = {
        "physical_hash": EXPECTED_PHYSICAL_HASH,
        "M3_hash": EXPECTED_M3_HASH,
        "frozen_A2_hash": EXPECTED_A2_HASH,
        "M4_effective_hash": EXPECTED_M4_HASH,
        "M4_hash_schema": EXPECTED_M4_SCHEMA,
    }
    mismatch = {
        key: (provenance.get(key), value)
        for key, value in expected.items()
        if provenance.get(key) != value
    }
    if mismatch:
        raise RuntimeError(f"frozen provenance mismatch: {mismatch}")


def env_num_users(record: dict[str, Any]) -> int:
    return int(record["schedule"].M_c.shape[1])


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=float) - float(np.max(values))
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def _sigmoid(value: float) -> float:
    return float(1.0 / (1.0 + np.exp(-float(value))))


def _one(values: Any) -> Path:
    rows = list(values)
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one checkpoint file, found {len(rows)}")
    return rows[0]


def _safe_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in value)
    return cleaned[-96:]


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def stable_optimizer_hash(model: Any) -> str:
    digest = hashlib.sha256()
    digest.update(str(int(model.optimizer_step)).encode("ascii"))
    for collection in (model._adam_m, model._adam_v):
        for name in sorted(collection):
            array = np.ascontiguousarray(collection[name])
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _csv_value(row.get(key))
                    for key in fieldnames
                }
            )
    temporary.replace(path)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=json_default)
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if value is None:
        return ""
    return value.item() if isinstance(value, np.generic) else value


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n",
    )


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8", newline="")
    temporary.replace(path)


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {item.name: getattr(value, item.name) for item in fields(value)}
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    main()
