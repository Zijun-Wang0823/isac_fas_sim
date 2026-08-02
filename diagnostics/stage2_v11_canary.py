from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from core.metrics import compute_fast_reward
from core.continuous_ports import (
    compute_continuous_switching_availability,
    normalized_to_continuous_positions,
)
from core.queue_ledger import apply_queue_interval, offered_service_bits
from core.solver_advisory import SolverAdvisoryCollector
from diagnostics.stage2_basis_stability import load_case
from diagnostics.stage2_v9_fasttrack import (
    DIFFICULT_IDS,
    FROZEN_IDS,
    SOURCE_CHECKPOINT,
    _bundle_complete,
    build_prospective_plan,
)
from diagnostics.stage2_v11_actual_hbf_authority import (
    DEFAULT_RUN_DIR,
    SOURCE_BUNDLE_DIR,
    THREE_CASE_IDS,
    _array_sha256,
    _file_sha256,
    _jsonable,
    _write_csv,
    _write_json,
    replay_bundle,
)
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import scaled_identity_v11_hbf_config
from solvers.stage2_scaled_identity import (
    Stage2ProductionRecorder,
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
    reconstruct_scaled_identity_bundle,
)
from train.continuous_stage1_common import (
    make_scenario9_offset_env,
    migrate_environment_snapshot_hbf_identity,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "docs/releases/layer1_stage2_v9_prospective_manifest.json"
EXPECTED_MANIFEST_HASH = (
    "7bd38ce56d51c459ddffff77eb19800c71456857d910f2656a625bff08aa9feb"
)


class _SwitchingCaseComplete(RuntimeError):
    pass


def _save_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for source in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in source.items():
                if value is None or value == "":
                    row[key] = value
                    continue
                if value in {"True", "False"}:
                    row[key] = value == "True"
                    continue
                try:
                    row[key] = json.loads(value)
                except (TypeError, json.JSONDecodeError):
                    row[key] = value
            rows.append(row)
    return rows


def _canonical_equal(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return bool(first["hashes"] == second["hashes"])


def _recompute_queue_and_reward(
    record: dict[str, Any],
    metric: Any,
    *,
    config: Any,
    qos_target_bps: np.ndarray,
    qos_epsilon_bps: float,
) -> tuple[Any, float, dict[str, Any]]:
    source = record["queue_ledger"]
    ledger = apply_queue_interval(
        queue_before=np.asarray(source.queue_before, dtype=float),
        arrivals_before_service=np.asarray(
            source.arrivals_before_service, dtype=float
        ),
        arrivals_after_service=np.asarray(
            source.arrivals_after_service, dtype=float
        ),
        offered_service=offered_service_bits(
            metric.rate_per_user, config.data_time
        ),
        queue_max_bits=config.queue_max_bits,
        backend="HBF",
        phase=str(source.phase),
        interval_index=int(source.interval_index),
    )
    reward, breakdown = compute_fast_reward(
        metric,
        rate_min=np.asarray(qos_target_bps, dtype=float),
        queue_lengths=ledger.queue_after,
        fd_result=None,
        schedule=record["schedule"],
        config=config,
        qos_epsilon_bps=float(qos_epsilon_bps),
    )
    return ledger, float(reward), breakdown


def _canary_row(
    case: dict[str, Any],
    physical: dict[str, Any],
    direct: dict[str, Any],
    reconstruction: dict[str, Any],
    *,
    generated: bool,
    source_reconstruction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    realized = physical["realized_gap"]
    audit = realized.hbf_result.audit or {}
    provisional_rates = np.asarray(
        audit["provisional_covariance_rate_per_user_bps"], dtype=float
    )
    actual_rates = np.asarray(audit["actual_rate_bps"], dtype=float)
    queue_ledger = physical.get("queue_ledger")
    dropped = (
        float(np.sum(queue_ledger.dropped_bits))
        if queue_ledger is not None
        else float("nan")
    )
    queue_after = np.asarray(
        physical.get("queue_after", getattr(queue_ledger, "queue_after", [])),
        dtype=float,
    )
    reward = float(physical["fast_reward"])
    numerical = bool(
        reconstruction["all_checks_pass"]
        and direct["solve_audit"]["stage2_solver_invocations"] == 1
        and direct["solve_audit"]["stage2_retry_count"] == 0
        and direct["solve_audit"]["stage2_fallback_count"] == 0
        and direct["solve_audit"]["stage2_scs_call_count"] == 0
        and audit.get("v11_solver_contract_valid", False)
    )
    final = bool(
        numerical
        and audit.get("factorization_valid", False)
        and audit.get("physical_power_budget_valid", False)
        and audit.get("factorized_hbf_gamma_fraction") == 1.0
        and audit.get("active_user_rate_target_fraction") == 1.0
        and audit.get("actual_hbf_sensing_quality_valid", False)
        and audit.get("actual_hbf_authoritative_acceptance_valid", False)
        and np.all(np.isfinite(queue_after))
        and dropped == 0.0
        and np.isfinite(reward)
    )
    raw_checks = audit.get("raw_stage2_candidate_postcheck_checks", {})
    return {
        "case_id": case["case_id"],
        "case_order": int(case["case_order"]),
        "group": case["group"],
        "role": case["role"],
        "generated_in_v11": bool(generated),
        "service_case_phase": physical.get("service_case_phase", "normal_data"),
        "switching_blackout": physical.get("switching_blackout", False),
        "switching_num_survivors": physical.get("switching_num_survivors"),
        "observation_hash": case["observation_hash"],
        "action_hash": case["action_hash"],
        "planned_input_hash": case["planned_input_hash"],
        "channel_hash": physical.get("channel_hash"),
        "schedule_hash": physical.get("schedule_hash"),
        "canonical_hashes": reconstruction["hashes"],
        "canonical_reconstruction_passed": reconstruction["all_checks_pass"],
        "source_canonical_hashes_match": (
            True
            if source_reconstruction is None
            else _canonical_equal(source_reconstruction, reconstruction)
        ),
        "stage2_numerical_schema": audit["stage2_numerical_schema"],
        "stage2_numerical_contract_hash": audit[
            "stage2_numerical_contract_hash"
        ],
        "solver_invocations": direct["solve_audit"][
            "stage2_solver_invocations"
        ],
        "retry_count": direct["solve_audit"]["stage2_retry_count"],
        "fallback_count": direct["solve_audit"]["stage2_fallback_count"],
        "scs_call_count": direct["solve_audit"]["stage2_scs_call_count"],
        "numerical_pass": numerical,
        "raw_psd_pass": bool(raw_checks.get("psd_within_tolerance", False)),
        "raw_minimum_eigenvalue": audit[
            "raw_stage2_candidate_minimum_eigenvalue"
        ],
        "projection_applied": audit["projection_applied"],
        "projection_applied_block_count": audit[
            "projection_applied_block_count"
        ],
        "aggregate_projection_correction": audit[
            "aggregate_frobenius_correction"
        ],
        "aggregate_relative_projection_correction": audit[
            "aggregate_relative_frobenius_correction"
        ],
        "provisional_sensing": audit[
            "provisional_covariance_sensing_utility"
        ],
        "actual_hbf_sensing": audit["actual_hbf_sensing_utility"],
        "sensing_degradation": float(
            audit["provisional_covariance_sensing_utility"]
            - audit["actual_hbf_sensing_utility"]
        ),
        "sensing_quality_pass": audit[
            "actual_hbf_sensing_quality_valid"
        ],
        "maximum_per_user_absolute_rate_change_bps": float(
            np.max(np.abs(actual_rates - provisional_rates), initial=0.0)
        ),
        "provisional_rates_bps": provisional_rates,
        "actual_hbf_rates_bps": actual_rates,
        "actual_hbf_power_w": audit["post_factorization_exact_power_w"],
        "factorization_pass": audit["factorization_valid"],
        "actual_hbf_power_pass": audit["physical_power_budget_valid"],
        "actual_hbf_gamma_fraction": audit["factorized_hbf_gamma_fraction"],
        "actual_hbf_gamma_pass": audit["factorized_hbf_gamma_fraction"] == 1.0,
        "actual_hbf_active_rate_fraction": audit[
            "active_user_rate_target_fraction"
        ],
        "actual_hbf_active_rate_pass": audit[
            "active_user_rate_target_fraction"
        ]
        == 1.0,
        "actual_hbf_authority_pass": audit[
            "actual_hbf_authoritative_acceptance_valid"
        ],
        "q_abs": audit.get("q_abs_hbf_by_object"),
        "q_rel": audit.get("q_rel_hbf_by_object"),
        "fairness_satisfied": audit.get("relative_fairness_satisfied"),
        "queue_after_bits": queue_after,
        "dropped_bits": dropped,
        "final_reward": reward,
        "final_reward_finite": bool(np.isfinite(reward)),
        "final_effect_pass": final,
    }


def _generate_switching_case(
    case: dict[str, Any],
    *,
    runtime: dict[str, Any],
    config: Any,
    env: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    state_id = int(case["state_id"])
    source = runtime["records"][state_id]
    snapshot, migration = migrate_environment_snapshot_hbf_identity(
        source["snapshot"], env, config
    )
    env.restore_full_snapshot(copy.deepcopy(snapshot))
    action = runtime["switch_actions"][state_id]
    target_positions = normalized_to_continuous_positions(
        action.target_positions_normalized, config
    )
    availability = compute_continuous_switching_availability(
        env.current_positions_meters, target_positions, config
    )
    original = env._compute_switching_phase

    # A frozen move may legitimately move every element. In that case the
    # switching phase is a physical blackout and has no Stage-2 input; use the
    # first post-switch service interval from the same immutable state/action.
    if availability.num_survivors == 0:
        original_advance = env._advance_mobility
        advance_count = 0

        def stop_after_first_post_switch_interval(duration: float) -> Any:
            nonlocal advance_count
            result = original_advance(duration)
            advance_count += 1
            if advance_count == 3:
                raise _SwitchingCaseComplete()
            return result

        env._advance_mobility = stop_after_first_post_switch_interval
        try:
            with SolverAdvisoryCollector(
                diagnostic="stage2_v11_prospective_switch_blackout_service",
                state_id=state_id,
            ), Stage2ProductionRecorder() as recorder:
                try:
                    env.step_top(action)
                except _SwitchingCaseComplete:
                    pass
        finally:
            env._advance_mobility = original_advance
        direct_rows = list(recorder.records)
        physical_rows = list(env.last_fast_records)
        service_phase = "post_switch_interval_0_after_full_blackout"
    else:
        def switching_only(availability: Any) -> Any:
            original(availability)
            raise _SwitchingCaseComplete()

        env._compute_switching_phase = switching_only
        try:
            with SolverAdvisoryCollector(
                diagnostic="stage2_v11_prospective_switching",
                state_id=state_id,
            ), Stage2ProductionRecorder() as recorder:
                try:
                    env.step_top(action)
                except _SwitchingCaseComplete:
                    pass
        finally:
            env._compute_switching_phase = original
        direct_rows = [
            row
            for row in recorder.records
            if int(row["solver_advisory_context"].get("fast_interval", -999))
            == -1
        ]
        if len(recorder.records) == 1:
            direct_rows = list(recorder.records)
        physical_rows = [
            row
            for row in env.last_switching_interval_records
            if row.get("realized_gap") is not None
        ]
        service_phase = "switching_survivor_service"
    if len(direct_rows) != 1 or len(physical_rows) != 1:
        raise RuntimeError(
            f"{case['case_id']}: incomplete switching generation "
            f"direct={len(direct_rows)} all_direct={len(recorder.records)} "
            f"physical={len(physical_rows)}"
        )
    direct = direct_rows[0]
    physical = copy.deepcopy(physical_rows[0])
    physical["service_case_phase"] = service_phase
    physical["switching_blackout"] = availability.num_survivors == 0
    physical["switching_num_survivors"] = availability.num_survivors
    physical["switching_time"] = availability.switching_time
    physical["switching_energy"] = availability.switching_energy
    metric = physical["realized_gap"].hbf_metric
    reward, breakdown = compute_fast_reward(
        metric,
        rate_min=env.frozen_qos_target_bps,
        queue_lengths=physical["queue_ledger"].queue_after,
        fd_result=None,
        schedule=physical["schedule"],
        config=config,
        qos_epsilon_bps=env.qos_config.epsilon_bps,
    )
    physical["fast_metric"] = metric
    physical["hbf_fast_metric"] = metric
    physical["fast_reward"] = float(reward)
    physical["fast_reward_breakdown"] = breakdown
    physical["queue_after"] = physical["queue_ledger"].queue_after.copy()
    physical["channel_hash"] = semantic_value_sha256(
        {"h": physical["channel"].h, "a": physical["channel"].a}
    )
    physical["schedule_hash"] = semantic_value_sha256(
        {
            "M_c": physical["schedule"].M_c,
            "M_s": physical["schedule"].M_s,
        }
    )
    reconstruction = reconstruct_scaled_identity_bundle(direct)
    bundle = {
        "schema_version": "stage2_v11_prospective_case_bundle_v1",
        "case_id": case["case_id"],
        "state_id": state_id,
        "observation_hash": case["observation_hash"],
        "action_hash": case["action_hash"],
        "planned_input_hash": case["planned_input_hash"],
        "pre_action_snapshot": snapshot,
        "snapshot_migration": migration,
        "action": copy.deepcopy(action),
        "physical_record": physical,
        "direct_stage2": direct,
        "v11_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "never_training": True,
    }
    return physical, direct, {"bundle": bundle, "reconstruction": reconstruction}


def _generate_difficult_case(
    case: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    loaded = load_case(case["direct_locator"])
    with Stage2ProductionRecorder() as recorder:
        realized = realized_hbf_gap_and_metrics(
            loaded["channel"],
            loaded["fd_result"],
            loaded["schedule"],
            loaded["config"],
            available_array_view=loaded["available_array_view"],
            hbf_preservation_config=scaled_identity_v11_hbf_config(),
            qos_target_bps=loaded["qos_target_bps"],
            gamma_min=loaded["gamma_min"],
            sensing_weights=loaded["sensing_weights"],
            fixed_analog_parameters=loaded["fixed_analog_parameters"],
            fixed_sensing_reference=loaded["fixed_sensing_reference"],
        )
    if len(recorder.records) != 1:
        raise RuntimeError(f"{case['case_id']}: expected one Stage-2 solve")
    direct = recorder.records[0]
    reconstruction = reconstruct_scaled_identity_bundle(direct)
    physical = copy.deepcopy(loaded["record"])
    physical["realized_gap"] = realized
    physical["hbf_fast_metric"] = realized.hbf_metric
    physical["fast_metric"] = realized.hbf_metric
    ledger, reward, breakdown = _recompute_queue_and_reward(
        physical,
        realized.hbf_metric,
        config=loaded["config"],
        qos_target_bps=loaded["qos_target_bps"],
        qos_epsilon_bps=loaded["qos_epsilon_bps"],
    )
    physical["queue_ledger"] = ledger
    physical["queue_after"] = ledger.queue_after.copy()
    physical["fast_reward"] = reward
    physical["fast_reward_breakdown"] = breakdown
    bundle = {
        "schema_version": "stage2_v11_prospective_case_bundle_v1",
        "case_id": case["case_id"],
        "state_id": case["state_id"],
        "observation_hash": case["observation_hash"],
        "action_hash": case["action_hash"] or "NOT_AVAILABLE",
        "planned_input_hash": case["planned_input_hash"],
        "source_direct_locator": case["direct_locator"],
        "direct_replay_input": loaded,
        "physical_record": physical,
        "direct_stage2": direct,
        "v11_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "never_training": True,
    }
    return physical, direct, {"bundle": bundle, "reconstruction": reconstruction}


def run_canary(run_dir: Path = DEFAULT_RUN_DIR) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["manifest_hash"] != EXPECTED_MANIFEST_HASH:
        raise RuntimeError("frozen prospective manifest hash mismatch")
    ordered_cases = []
    by_id = {row["case_id"]: row for row in manifest["cases"]}
    for index, case_id in enumerate(manifest["case_order"]):
        ordered_cases.append({**by_id[case_id], "case_order": index})

    planning_dir = run_dir / "manifest_reconstruction"
    rebuilt_manifest, runtime = build_prospective_plan(planning_dir)
    if rebuilt_manifest["manifest_hash"] != EXPECTED_MANIFEST_HASH:
        raise RuntimeError("independent manifest reconstruction mismatch")
    config = runtime["config"]
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v11_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )

    source_before = {
        path.name: _file_sha256(path)
        for path in sorted(SOURCE_BUNDLE_DIR.glob("*.pkl"))
    }
    if len(source_before) != 16:
        raise RuntimeError("expected exactly 16 protected source bundles")
    three = json.loads(
        (run_dir / "three_case_final_effect_summary.json").read_text(
            encoding="utf-8"
        )
    )
    three_rows = {row["case_id"]: row for row in three["rows"]}
    rows = _read_csv(run_dir / "canary_results.partial.csv")
    reconstruction_rows = _read_csv(
        run_dir / "reconstruction_results.partial.csv"
    )
    if len(rows) != len(reconstruction_rows):
        raise RuntimeError("canary partial result/reconstruction counts differ")
    completed_ids = [str(row["case_id"]) for row in rows]
    expected_prefix = [
        str(case["case_id"]) for case in ordered_cases[: len(completed_ids)]
    ]
    if completed_ids != expected_prefix:
        raise RuntimeError("canary partial results are not a frozen-order prefix")
    if any(not bool(row["final_effect_pass"]) for row in rows):
        raise RuntimeError("cannot resume after a persisted final-effect failure")
    generated_ids = [
        str(row["case_id"])
        for row in rows
        if bool(row["generated_in_v11"])
    ]
    package_dir = run_dir / "canary_packages"
    bundle_dir = run_dir / "prospective_bundles_v11_missing8"

    for case in ordered_cases:
        case_id = case["case_id"]
        if case_id in completed_ids:
            continue
        if case_id in THREE_CASE_IDS:
            source_path = SOURCE_BUNDLE_DIR / f"{case_id}.pkl"
            with source_path.open("rb") as handle:
                source_bundle = pickle.load(handle)
            source_reconstruction = reconstruct_scaled_identity_bundle(
                source_bundle["direct_stage2"]
            )
            package_path = (
                run_dir / "three_case_packages" / f"{case_id}.pkl"
            )
            with package_path.open("rb") as handle:
                package = pickle.load(handle)
            physical = {
                **source_bundle["physical_record"],
                "realized_gap": package["v11_realized_gap"],
            }
            queue_source = source_bundle["physical_record"]
            metric = package["v11_realized_gap"].hbf_metric
            ledger, reward, breakdown = _recompute_queue_and_reward(
                queue_source,
                metric,
                config=config,
                qos_target_bps=env.frozen_qos_target_bps,
                qos_epsilon_bps=env.qos_config.epsilon_bps,
            )
            physical.update(
                queue_ledger=ledger,
                queue_after=ledger.queue_after.copy(),
                fast_reward=reward,
                fast_reward_breakdown=breakdown,
            )
            direct = package["v11_direct_stage2"]
            reconstruction = reconstruct_scaled_identity_bundle(direct)
            row = _canary_row(
                case,
                physical,
                direct,
                reconstruction,
                generated=False,
                source_reconstruction=source_reconstruction,
            )
        elif case["group"] == "two_interval_normal":
            source_path = SOURCE_BUNDLE_DIR / f"{case_id}.pkl"
            row_detail, package = replay_bundle(
                source_path, config=config, env=env
            )
            source_reconstruction = reconstruct_scaled_identity_bundle(
                package["source_direct_stage2"]
            )
            direct = package["v11_direct_stage2"]
            reconstruction = reconstruct_scaled_identity_bundle(direct)
            source_bundle = None
            with source_path.open("rb") as handle:
                source_bundle = pickle.load(handle)
            physical = {
                **source_bundle["physical_record"],
                "realized_gap": package["v11_realized_gap"],
            }
            ledger, reward, breakdown = _recompute_queue_and_reward(
                source_bundle["physical_record"],
                package["v11_realized_gap"].hbf_metric,
                config=config,
                qos_target_bps=env.frozen_qos_target_bps,
                qos_epsilon_bps=env.qos_config.epsilon_bps,
            )
            physical.update(
                queue_ledger=ledger,
                queue_after=ledger.queue_after.copy(),
                fast_reward=reward,
                fast_reward_breakdown=breakdown,
            )
            row = _canary_row(
                case,
                physical,
                direct,
                reconstruction,
                generated=False,
                source_reconstruction=source_reconstruction,
            )
            package["detailed_result"] = row_detail
            _save_pickle(package_dir / f"{case_id}.pkl", package)
        elif case["group"] == "switching_service":
            physical, direct, payload = _generate_switching_case(
                case, runtime=runtime, config=config, env=env
            )
            reconstruction = payload["reconstruction"]
            row = _canary_row(
                case,
                physical,
                direct,
                reconstruction,
                generated=True,
            )
            bundle = payload["bundle"]
            completeness = _bundle_complete(bundle)
            bundle["completeness"] = completeness
            bundle["bundle_hash"] = semantic_value_sha256(
                {
                    "case_id": case_id,
                    "planned_input_hash": case["planned_input_hash"],
                    "canonical_hashes": reconstruction["hashes"],
                    "physical_state_hash": physical.get("physical_state_hash"),
                    "channel_hash": physical.get("channel_hash"),
                    "schedule_hash": physical.get("schedule_hash"),
                    "v11_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
                }
            )
            _save_pickle(bundle_dir / f"{case_id}.pkl", bundle)
            generated_ids.append(case_id)
        else:
            physical, direct, payload = _generate_difficult_case(case)
            reconstruction = payload["reconstruction"]
            row = _canary_row(
                case,
                physical,
                direct,
                reconstruction,
                generated=True,
            )
            bundle = payload["bundle"]
            completeness = _bundle_complete(bundle)
            completeness["identity"] = True
            completeness["predecision_scheduler_state"] = True
            bundle["completeness"] = completeness
            bundle["bundle_hash"] = semantic_value_sha256(
                {
                    "case_id": case_id,
                    "planned_input_hash": case["planned_input_hash"],
                    "canonical_hashes": reconstruction["hashes"],
                    "physical_state_hash": physical.get("physical_state_hash"),
                    "channel_hash": physical.get("channel_hash"),
                    "schedule_hash": physical.get("schedule_hash"),
                    "v11_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
                }
            )
            _save_pickle(bundle_dir / f"{case_id}.pkl", bundle)
            generated_ids.append(case_id)

        rows.append(row)
        reconstruction_rows.append(
            {
                "case_id": case_id,
                "case_order": case["case_order"],
                "generated_in_v11": row["generated_in_v11"],
                "canonical_reconstruction_passed": reconstruction[
                    "all_checks_pass"
                ],
                "source_canonical_hashes_match": row[
                    "source_canonical_hashes_match"
                ],
                **reconstruction["checks"],
                "canonical_hashes": reconstruction["hashes"],
            }
        )
        _write_csv(run_dir / "canary_results.partial.csv", rows)
        _write_csv(
            run_dir / "reconstruction_results.partial.csv",
            reconstruction_rows,
        )
        print(
            json.dumps(
                {
                    "case_id": case_id,
                    "index": case["case_order"],
                    "passed": row["final_effect_pass"],
                    "generated": row["generated_in_v11"],
                }
            ),
            flush=True,
        )
        if not row["final_effect_pass"]:
            break

    source_after = {
        path.name: _file_sha256(path)
        for path in sorted(SOURCE_BUNDLE_DIR.glob("*.pkl"))
    }
    complete = len(rows) == 24
    summary = {
        "schema_version": "stage2_v11_24case_canary_v1",
        "manifest_hash": manifest["manifest_hash"],
        "manifest_file_sha256": _file_sha256(MANIFEST_PATH),
        "stage2_numerical_schema": (
            V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "planned": 24,
        "completed": len(rows),
        "existing_source_bundle_count": len(source_before),
        "existing_source_bundles_byte_identical": source_before == source_after,
        "generated_missing_count": len(generated_ids),
        "generated_missing_case_ids": generated_ids,
        "independent_reconstruction_passes": sum(
            bool(row["canonical_reconstruction_passed"])
            for row in reconstruction_rows
        ),
        "canonical_hash_matches": sum(
            bool(row["source_canonical_hashes_match"])
            for row in reconstruction_rows
        ),
        "numerical_completions": sum(bool(row["numerical_pass"]) for row in rows),
        "covariance_realizations": sum(
            bool(row["projection_applied"] or row["raw_psd_pass"])
            for row in rows
        ),
        "factorization_passes": sum(
            bool(row["factorization_pass"]) for row in rows
        ),
        "actual_hbf_power_passes": sum(
            bool(row["actual_hbf_power_pass"]) for row in rows
        ),
        "actual_hbf_gamma_passes": sum(
            bool(row["actual_hbf_gamma_pass"]) for row in rows
        ),
        "actual_hbf_active_rate_passes": sum(
            bool(row["actual_hbf_active_rate_pass"]) for row in rows
        ),
        "actual_hbf_sensing_quality_passes": sum(
            bool(row["sensing_quality_pass"]) for row in rows
        ),
        "actual_hbf_authority_passes": sum(
            bool(row["actual_hbf_authority_pass"]) for row in rows
        ),
        "finite_final_rewards": sum(
            bool(row["final_reward_finite"]) for row in rows
        ),
        "raw_psd_passes": sum(bool(row["raw_psd_pass"]) for row in rows),
        "projection_required": sum(
            bool(row["projection_applied"]) for row in rows
        ),
        "maximum_raw_negative_eigenvalue_magnitude": max(
            (max(0.0, -float(row["raw_minimum_eigenvalue"])) for row in rows),
            default=0.0,
        ),
        "maximum_aggregate_projection_correction": max(
            (float(row["aggregate_projection_correction"]) for row in rows),
            default=0.0,
        ),
        "maximum_sensing_degradation": max(
            (float(row["sensing_degradation"]) for row in rows),
            default=0.0,
        ),
        "maximum_per_user_absolute_rate_change_bps": max(
            (
                float(row["maximum_per_user_absolute_rate_change_bps"])
                for row in rows
            ),
            default=0.0,
        ),
        "final_reward_minimum": min(
            (float(row["final_reward"]) for row in rows), default=float("nan")
        ),
        "final_reward_maximum": max(
            (float(row["final_reward"]) for row in rows), default=float("nan")
        ),
        "retry_count": sum(int(row["retry_count"]) for row in rows),
        "fallback_count": sum(int(row["fallback_count"]) for row in rows),
        "scs_call_count": sum(int(row["scs_call_count"]) for row in rows),
        "all_24_passed": bool(
            complete
            and len(generated_ids) == 8
            and source_before == source_after
            and all(row["final_effect_pass"] for row in rows)
            and all(
                row["canonical_reconstruction_passed"]
                and row["source_canonical_hashes_match"]
                for row in reconstruction_rows
            )
        ),
        "rows": rows,
        "reconstruction_rows": reconstruction_rows,
    }
    _write_json(run_dir / "canary_summary.json", summary)
    _write_csv(run_dir / "canary_results.csv", rows)
    _write_csv(run_dir / "reconstruction_results.csv", reconstruction_rows)
    return summary


if __name__ == "__main__":
    result = run_canary()
    if not result["all_24_passed"]:
        raise SystemExit("FAIL_V11_24CASE_FINAL_EFFECT")
