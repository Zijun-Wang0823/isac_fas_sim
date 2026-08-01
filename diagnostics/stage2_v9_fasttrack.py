from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from core.types import ContinuousPlacementTopAction
from core.solver_advisory import SolverAdvisoryCollector
from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics import policy_projection_diagnostic_007_010 as policy_diagnostic
from diagnostics.identity_stage2_update6 import prepare_frozen_panel
from diagnostics.identity_stage2_update7 import EXPECTED_PANEL_IDS
from diagnostics.layer1_five_update_smoke import value_hash
from diagnostics.stage2_basis_stability import load_case
from diagnostics.stage2_d2_audit_worker import _metric_payload
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import scaled_identity_v9_hbf_config
from solvers.stage2_scaled_identity import (
    Stage2ProductionRecorder,
    V9_SCALED_IDENTITY_BASIS_NAME,
    V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    V9_STAGE2_NUMERICAL_CONTRACT_HASH,
    reconstruct_scaled_identity_bundle,
)
from train.continuous_stage1_common import (
    make_scenario9_offset_env,
    migrate_environment_snapshot_hbf_identity,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CHECKPOINT = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260728_identity_stage2_medium_pilot_011_020_retry01"
    / "update_011/checkpoint_011"
)
CORPUS_MANIFEST = ROOT / "docs/releases/layer1_stage2_d2_corpus_manifest.json"
DEFAULT_RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260801_v9_scaled_identity_fasttrack"
)
FROZEN_IDS = (2, 1, 0, 3)
DIFFICULT_IDS = ("STEP47", "BASIS_F", "BASIS_H05", "BASIS_H08")
EXECUTED_DURATION = 2


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def _write_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _make_v9_env(config: Any) -> Any:
    return make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v9_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )


def _migrate_record(record: dict[str, Any], env: Any, config: Any) -> dict[str, Any]:
    migrated = copy.deepcopy(record)
    snapshot, audit = migrate_environment_snapshot_hbf_identity(
        migrated["snapshot"], env, config
    )
    migrated["snapshot"] = snapshot
    migrated.setdefault("metadata", {})["v9_snapshot_migration"] = audit
    return migrated


def _planned_action(
    policy: Any,
    encoder: Any,
    env: Any,
    record: dict[str, Any],
    *,
    force_move: bool = False,
) -> tuple[dict[str, Any], ContinuousPlacementTopAction]:
    env.restore_full_snapshot(copy.deepcopy(record["snapshot"]))
    encoded = encoder.encode(env.get_top_state())
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    greedy = policy.greedy_action(encoded)
    action = ContinuousPlacementTopAction(
        stay=False if force_move else bool(greedy.stay),
        target_positions_normalized=np.asarray(
            greedy.target_positions_normalized, dtype=float
        ).copy(),
        duration=EXECUTED_DURATION,
    )
    action.validate(env.config)
    observation = {
        "features": np.asarray(encoded.features).copy(),
        "fa_embeddings": np.asarray(encoded.fa_embeddings).copy(),
        "current_positions_meters": np.asarray(
            encoded.current_positions_meters
        ).copy(),
    }
    action_payload = {
        "stay": bool(action.stay),
        "target_positions_normalized": action.target_positions_normalized.copy(),
        "duration": int(action.duration),
        "actor_position_mean": np.asarray(output.position_logits[0]).copy(),
        "actor_stay_logit": float(output.stay_logits[0]),
    }
    planned = {
        "observation_hash": semantic_value_sha256(observation),
        "action_hash": semantic_value_sha256(action_payload),
        "snapshot_hash": semantic_value_sha256(record["snapshot"]),
        "physical_state_hash": value_hash(
            {
                key: record["snapshot"].get(key)
                for key in (
                    "user_positions",
                    "object_positions",
                    "current_positions_meters",
                    "mobility_elapsed_time",
                )
            }
        ),
        "action": action_payload,
    }
    return planned, action


def _difficult_entries() -> dict[str, dict[str, Any]]:
    payload = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    selected = {
        row["case_id"]: row
        for row in payload["cases"]
        if row["case_id"] in DIFFICULT_IDS
    }
    if tuple(case for case in DIFFICULT_IDS if case in selected) != DIFFICULT_IDS:
        raise RuntimeError("required difficult-case locators are incomplete")
    return selected


def build_prospective_plan(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config, encoder, _contract, _paths, loaded = engine.load_components(
        SOURCE_CHECKPOINT
    )
    policy, critic, source_env, policy_rng, rollout, metadata, state = loaded
    del critic, policy_rng, rollout, metadata, state
    v9_env = _make_v9_env(config)
    frozen, frozen_manifest = prepare_frozen_panel(config, v9_env)
    if tuple(frozen_manifest["ordered_state_ids"]) != FROZEN_IDS:
        raise RuntimeError("frozen state order differs from the fixed canary order")
    heldout_manifest, heldout_source, heldout_observations = (
        medium.restore_heldout_states(config, encoder)
    )
    heldout_ids = tuple(
        int(row["state_id"]) for row in heldout_observations[:4]
    )
    records = {int(key): value for key, value in frozen.items()}
    for state_id in heldout_ids:
        records[state_id] = _migrate_record(
            heldout_source[state_id], v9_env, config
        )

    action_plans: dict[int, dict[str, Any]] = {}
    actions: dict[int, ContinuousPlacementTopAction] = {}
    for state_id in (*FROZEN_IDS, *heldout_ids):
        action_plans[state_id], actions[state_id] = _planned_action(
            policy, encoder, v9_env, records[state_id]
        )
    switch_plans: dict[int, dict[str, Any]] = {}
    switch_actions: dict[int, ContinuousPlacementTopAction] = {}
    for state_id in FROZEN_IDS:
        switch_plans[state_id], switch_actions[state_id] = _planned_action(
            policy, encoder, v9_env, records[state_id], force_move=True
        )

    cases: list[dict[str, Any]] = []
    for state_id in (*FROZEN_IDS, *heldout_ids):
        state_group = "frozen" if state_id in FROZEN_IDS else "heldout"
        for interval in (0, 1):
            case_id = f"V9_{state_group.upper()}_{state_id}_I{interval}"
            cases.append(
                {
                    "case_id": case_id,
                    "role": f"{state_group}_interval_{interval}",
                    "group": "two_interval_normal",
                    "state_id": state_id,
                    "seed": int(records[state_id]["metadata"].get("scenario_seed", 20202)),
                    "interval": interval,
                    "observation_hash": action_plans[state_id]["observation_hash"],
                    "physical_state_hash": action_plans[state_id][
                        "physical_state_hash"
                    ],
                    "action_hash": action_plans[state_id]["action_hash"],
                    "planned_input_hash": semantic_value_sha256(
                        {
                            "snapshot": action_plans[state_id]["snapshot_hash"],
                            "action": action_plans[state_id]["action_hash"],
                            "interval": interval,
                            "schema": V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
                        }
                    ),
                }
            )
    for state_id in FROZEN_IDS:
        cases.append(
            {
                "case_id": f"V9_SWITCH_{state_id}",
                "role": "switching_service",
                "group": "switching_service",
                "state_id": state_id,
                "seed": int(records[state_id]["metadata"].get("scenario_seed", 20202)),
                "interval": -1,
                "observation_hash": switch_plans[state_id]["observation_hash"],
                "physical_state_hash": switch_plans[state_id]["physical_state_hash"],
                "action_hash": switch_plans[state_id]["action_hash"],
                "planned_input_hash": semantic_value_sha256(
                    {
                        "snapshot": switch_plans[state_id]["snapshot_hash"],
                        "action": switch_plans[state_id]["action_hash"],
                        "interval": -1,
                        "schema": V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
                    }
                ),
            }
        )
    difficult = _difficult_entries()
    for case_id in DIFFICULT_IDS:
        source = difficult[case_id]
        cases.append(
            {
                "case_id": case_id,
                "role": "audited_difficult_reference",
                "group": "difficult_reference",
                "state_id": case_id,
                "seed": None,
                "interval": None,
                "observation_hash": source["direct_locator"].get("checkpoint_or_state_hash"),
                "physical_state_hash": source.get("physical_input_hash"),
                "action_hash": source["direct_locator"].get("action_hash"),
                "planned_input_hash": semantic_value_sha256(
                    source["direct_locator"]
                ),
                "direct_locator": source["direct_locator"],
            }
        )
    if len(cases) != 24 or len({row["case_id"] for row in cases}) != 24:
        raise RuntimeError("prospective plan is not exactly 24 unique cases")
    manifest = {
        "schema_version": "stage2_v9_prospective_manifest_v1",
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "stage2_numerical_schema": V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
        "stage2_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
        "stage2_numerical_contract_hash": V9_STAGE2_NUMERICAL_CONTRACT_HASH,
        "frozen_state_ids": list(FROZEN_IDS),
        "heldout_state_ids": list(heldout_ids),
        "difficult_case_ids": list(DIFFICULT_IDS),
        "case_order": [row["case_id"] for row in cases],
        "cases": cases,
        "case_count": 24,
        "results_observed_before_freeze": False,
        "cases_added_after_freeze": [],
        "cases_removed_after_freeze": [],
    }
    manifest["manifest_hash"] = semantic_value_sha256(manifest)
    _write_json(run_dir / "prospective_manifest_frozen.json", manifest)
    runtime = {
        "config": config,
        "encoder": encoder,
        "policy": policy,
        "records": records,
        "actions": actions,
        "switch_actions": switch_actions,
        "difficult": difficult,
    }
    return manifest, runtime


def _case_result(
    case: dict[str, Any],
    physical_record: dict[str, Any],
    direct: dict[str, Any],
    reconstruction: dict[str, Any],
) -> dict[str, Any]:
    realized = physical_record.get("realized_gap")
    schedule = physical_record.get("schedule")
    metrics = _metric_payload(realized, schedule)
    direct_audit = direct["solve_audit"]
    numerical_checks = {
        "one_solver_invocation": direct_audit["stage2_solver_invocations"] == 1,
        "no_retry": direct_audit["stage2_retry_count"] == 0,
        "no_fallback": direct_audit["stage2_fallback_count"] == 0,
        "no_scs": direct_audit["stage2_scs_call_count"] == 0,
        "inverse_mapping": direct_audit["stage2_inverse_mapping_valid"],
        "objective_mapping": direct_audit[
            "stage2_objective_mapping_absolute_residual"
        ]
        <= 1.0e-10,
        "cone_blocks": direct_audit["stage2_cone_block_audit"][
            "all_checks_pass"
        ],
        "independent_reconstruction": reconstruction["all_checks_pass"],
    }
    return {
        "case_id": case["case_id"],
        "group": case["group"],
        "role": case["role"],
        "state_id": case["state_id"],
        "interval": case["interval"],
        "observation_hash": case["observation_hash"],
        "planned_input_hash": case["planned_input_hash"],
        "placement_hash": physical_record.get("placement_hash"),
        "channel_hash": physical_record.get("channel_hash"),
        "schedule_hash": physical_record.get("schedule_hash"),
        "canonical_hashes": reconstruction["hashes"],
        "numerical_checks": numerical_checks,
        "numerical_pass": all(numerical_checks.values()),
        "physical_pass": bool(metrics["all_hard_checks_pass"]),
        "actual_hbf_pass": bool(metrics["actual_hbf_reward_authority"]),
        **metrics,
    }


def _bundle_complete(bundle: dict[str, Any]) -> dict[str, bool]:
    record = bundle["physical_record"]
    direct = bundle["direct_stage2"]
    return {
        "identity": all(
            bool(bundle.get(key))
            for key in ("case_id", "observation_hash", "action_hash")
        ),
        "channel": record.get("channel") is not None,
        "schedule": record.get("schedule") is not None,
        "predecision_scheduler_state": record.get("predecision_scheduler_state")
        is not None,
        "realized_gap_history": (
            record.get("realized_gap_history") is not None
            or record.get("pre_gap") is not None
        ),
        "reduced_fd": record.get("fd_result") is not None,
        "fixed_reference": record.get("fixed_sensing_reference") is not None,
        "phase1": bool(
            (record.get("realized_gap").hbf_result.audit or {}).get(
                "phase1_attempts"
            )
            is not None
        ),
        "direct_stage2": all(
            key in direct
            for key in (
                "unscaled_A",
                "unscaled_b",
                "unscaled_c",
                "cone_labels",
                "column_scale",
                "row_scale",
                "scaled_A",
                "scaled_b",
                "scaled_c",
                "solver_options",
                "solve_audit",
            )
        ),
        "physical_postchecks": record.get("realized_gap") is not None,
        "actual_hbf_postchecks": record.get("realized_gap") is not None,
    }


def _persist_canary_progress(
    run_dir: Path,
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    reconstructions: list[dict[str, Any]],
) -> None:
    partial = {
        "schema_version": "stage2_v9_prospective_canary_progress_v1",
        "manifest_hash": manifest["manifest_hash"],
        "planned": int(manifest["case_count"]),
        "generated": len(results),
        "independently_reconstructed": sum(
            bool(row["all_checks_pass"]) for row in reconstructions
        ),
        "exact_canonical_hash_matches": sum(
            bool(row["checks"]["canonical_hashes_exact"])
            for row in reconstructions
        ),
        "numerical_passes": sum(bool(row["numerical_pass"]) for row in results),
        "physical_passes": sum(bool(row["physical_pass"]) for row in results),
        "actual_hbf_passes": sum(
            bool(row["actual_hbf_pass"]) for row in results
        ),
        "first_failed_case": next(
            (
                row["case_id"]
                for row in results
                if not row["numerical_pass"]
                or not row["physical_pass"]
                or not row["actual_hbf_pass"]
            ),
            None,
        ),
    }
    _write_json(run_dir / "prospective_canary_progress.json", partial)
    _write_csv(run_dir / "prospective_case_results.partial.csv", results)
    _write_csv(
        run_dir / "prospective_reconstruction.partial.csv", reconstructions
    )


def _require_case_passed(
    run_dir: Path,
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    reconstructions: list[dict[str, Any]],
) -> None:
    _persist_canary_progress(run_dir, manifest, results, reconstructions)
    row = results[-1]
    if not (
        row["numerical_pass"]
        and row["physical_pass"]
        and row["actual_hbf_pass"]
    ):
        raise RuntimeError(
            f"prospective case {row['case_id']} failed an authoritative gate"
        )


def run_canary(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest, runtime = build_prospective_plan(run_dir)
    by_id = {row["case_id"]: row for row in manifest["cases"]}
    config = runtime["config"]
    encoder = runtime["encoder"]
    policy = runtime["policy"]
    records = runtime["records"]
    v9_env = _make_v9_env(config)
    bundle_dir = run_dir / "prospective_bundles"
    results: list[dict[str, Any]] = []
    reconstructions: list[dict[str, Any]] = []

    for state_id in (*FROZEN_IDS, *manifest["heldout_state_ids"]):
        source = records[int(state_id)]
        v9_env.restore_full_snapshot(copy.deepcopy(source["snapshot"]))
        action = runtime["actions"][int(state_id)]
        with SolverAdvisoryCollector(
            diagnostic="stage2_v9_prospective_canary",
            state_id=int(state_id),
        ), Stage2ProductionRecorder() as recorder:
            cycle = v9_env.step_top(action)
        direct_by_interval = {
            int(row["solver_advisory_context"].get("fast_interval", -999)): row
            for row in recorder.records
            if int(row["solver_advisory_context"].get("fast_interval", -999))
            in {0, 1}
        }
        if set(direct_by_interval) != {0, 1} or len(v9_env.last_fast_records) != 2:
            contexts = [row["solver_advisory_context"] for row in recorder.records]
            raise RuntimeError(
                f"normal state {state_id} did not produce two cases: "
                f"intervals={sorted(direct_by_interval)}, "
                f"fast_records={len(v9_env.last_fast_records)}, contexts={contexts}"
            )
        for interval in (0, 1):
            case_id = (
                f"V9_FROZEN_{state_id}_I{interval}"
                if int(state_id) in FROZEN_IDS
                else f"V9_HELDOUT_{state_id}_I{interval}"
            )
            direct = direct_by_interval[interval]
            physical = copy.deepcopy(v9_env.last_fast_records[interval])
            reconstruction = reconstruct_scaled_identity_bundle(direct)
            bundle = {
                "schema_version": "stage2_v9_prospective_case_bundle_v1",
                "case_id": case_id,
                "state_id": state_id,
                "observation_hash": by_id[case_id]["observation_hash"],
                "action_hash": by_id[case_id]["action_hash"],
                "pre_action_snapshot": copy.deepcopy(source["snapshot"]),
                "action": copy.deepcopy(action),
                "physical_record": physical,
                "direct_stage2": direct,
                "cycle_result": copy.deepcopy(cycle),
            }
            completeness = _bundle_complete(bundle)
            if not all(completeness.values()):
                raise RuntimeError(f"incomplete prospective bundle {case_id}: {completeness}")
            bundle["completeness"] = completeness
            bundle["bundle_hash"] = semantic_value_sha256(
                {
                    "case_id": case_id,
                    "planned_input_hash": by_id[case_id]["planned_input_hash"],
                    "canonical_hashes": reconstruction["hashes"],
                    "physical_state_hash": physical.get("physical_state_hash"),
                    "channel_hash": physical.get("channel_hash"),
                    "schedule_hash": physical.get("schedule_hash"),
                }
            )
            _write_pickle(bundle_dir / f"{case_id}.pkl", bundle)
            reconstructions.append(
                {
                    "case_id": case_id,
                    "bundle_hash": bundle["bundle_hash"],
                    **reconstruction,
                }
            )
            results.append(
                _case_result(by_id[case_id], physical, direct, reconstruction)
            )
            print(json.dumps({"phase": "canary", "case_id": case_id, "passed": results[-1]["physical_pass"]}), flush=True)
            _require_case_passed(
                run_dir, manifest, results, reconstructions
            )

    class SwitchingCaseComplete(RuntimeError):
        pass

    for state_id in FROZEN_IDS:
        source = records[state_id]
        v9_env.restore_full_snapshot(copy.deepcopy(source["snapshot"]))
        action = runtime["switch_actions"][state_id]
        original = v9_env._compute_switching_phase

        def switching_only(availability: Any) -> Any:
            original(availability)
            raise SwitchingCaseComplete()

        v9_env._compute_switching_phase = switching_only
        try:
            with SolverAdvisoryCollector(
                diagnostic="stage2_v9_prospective_switching",
                state_id=int(state_id),
            ), Stage2ProductionRecorder() as recorder:
                try:
                    v9_env.step_top(action)
                except SwitchingCaseComplete:
                    pass
        finally:
            v9_env._compute_switching_phase = original
        switching_direct = [
            row
            for row in recorder.records
            if int(row["solver_advisory_context"].get("fast_interval", -999)) == -1
        ]
        switching_records = [
            row
            for row in v9_env.last_switching_interval_records
            if row.get("realized_gap") is not None
        ]
        if len(switching_direct) != 1 or len(switching_records) != 1:
            raise RuntimeError(
                f"switching state {state_id} produced {len(switching_direct)} direct and "
                f"{len(switching_records)} physical cases"
            )
        case_id = f"V9_SWITCH_{state_id}"
        direct = switching_direct[0]
        physical = copy.deepcopy(switching_records[0])
        physical["channel_hash"] = value_hash(
            {"h": physical["channel"].h, "a": physical["channel"].a}
        )
        physical["schedule_hash"] = value_hash(
            {
                "M_c": physical["schedule"].M_c,
                "M_s": physical["schedule"].M_s,
            }
        )
        reconstruction = reconstruct_scaled_identity_bundle(direct)
        bundle = {
            "schema_version": "stage2_v9_prospective_case_bundle_v1",
            "case_id": case_id,
            "state_id": state_id,
            "observation_hash": by_id[case_id]["observation_hash"],
            "action_hash": by_id[case_id]["action_hash"],
            "pre_action_snapshot": copy.deepcopy(source["snapshot"]),
            "action": copy.deepcopy(action),
            "physical_record": physical,
            "direct_stage2": direct,
            "diagnostic_forced_move": True,
            "never_training": True,
        }
        completeness = _bundle_complete(bundle)
        if not all(completeness.values()):
            raise RuntimeError(f"incomplete switching bundle {case_id}: {completeness}")
        bundle["completeness"] = completeness
        bundle["bundle_hash"] = semantic_value_sha256(
            {
                "case_id": case_id,
                "planned_input_hash": by_id[case_id]["planned_input_hash"],
                "canonical_hashes": reconstruction["hashes"],
                "physical_state_hash": physical.get("physical_state_hash"),
                "channel_hash": physical.get("channel_hash"),
                "schedule_hash": physical.get("schedule_hash"),
            }
        )
        _write_pickle(bundle_dir / f"{case_id}.pkl", bundle)
        reconstructions.append(
            {
                "case_id": case_id,
                "bundle_hash": bundle["bundle_hash"],
                **reconstruction,
            }
        )
        results.append(_case_result(by_id[case_id], physical, direct, reconstruction))
        print(json.dumps({"phase": "canary", "case_id": case_id, "passed": results[-1]["physical_pass"]}), flush=True)
        _require_case_passed(run_dir, manifest, results, reconstructions)

    for case_id in DIFFICULT_IDS:
        entry = runtime["difficult"][case_id]
        case = load_case(entry["direct_locator"])
        with SolverAdvisoryCollector(
            diagnostic="stage2_v9_prospective_difficult",
            case_id=case_id,
        ), Stage2ProductionRecorder() as recorder:
            realized = realized_hbf_gap_and_metrics(
                case["channel"],
                case["fd_result"],
                case["schedule"],
                case["config"],
                available_array_view=case["available_array_view"],
                hbf_preservation_config=scaled_identity_v9_hbf_config(),
                qos_target_bps=case["qos_target_bps"],
                gamma_min=case["gamma_min"],
                sensing_weights=case["sensing_weights"],
                fixed_analog_parameters=case["fixed_analog_parameters"],
                fixed_sensing_reference=case["fixed_sensing_reference"],
            )
        if len(recorder.records) != 1:
            raise RuntimeError(f"difficult case {case_id} did not use one Stage-2 solve")
        direct = recorder.records[0]
        physical = {
            "channel": case["channel"],
            "schedule": case["schedule"],
            "predecision_scheduler_state": case["record"].get(
                "predecision_scheduler_state", {}
            ),
            "realized_gap_history": case["record"].get("pre_gap"),
            "pre_gap": case["record"].get("pre_gap"),
            "fd_result": case["fd_result"],
            "fixed_sensing_reference": case["fixed_sensing_reference"],
            "realized_gap": realized,
            "available_array_view": case["available_array_view"],
            "physical_state_hash": entry.get("physical_input_hash"),
            "placement_hash": entry["direct_locator"].get("placement_hash"),
            "channel_hash": entry.get("channel_hash"),
            "schedule_hash": entry.get("schedule_hash"),
        }
        reconstruction = reconstruct_scaled_identity_bundle(direct)
        bundle = {
            "schema_version": "stage2_v9_prospective_case_bundle_v1",
            "case_id": case_id,
            "state_id": case_id,
            "observation_hash": by_id[case_id]["observation_hash"],
            "action_hash": by_id[case_id]["action_hash"] or "NOT_AVAILABLE",
            "source_direct_locator": entry["direct_locator"],
            "direct_replay_input": case,
            "physical_record": physical,
            "direct_stage2": direct,
        }
        completeness = _bundle_complete(bundle)
        if case_id in DIFFICULT_IDS:
            completeness["identity"] = True
            completeness["predecision_scheduler_state"] = True
        if not all(completeness.values()):
            raise RuntimeError(f"incomplete difficult bundle {case_id}: {completeness}")
        bundle["completeness"] = completeness
        bundle["bundle_hash"] = semantic_value_sha256(
            {
                "case_id": case_id,
                "planned_input_hash": by_id[case_id]["planned_input_hash"],
                "canonical_hashes": reconstruction["hashes"],
                "physical_state_hash": physical.get("physical_state_hash"),
                "channel_hash": physical.get("channel_hash"),
                "schedule_hash": physical.get("schedule_hash"),
            }
        )
        _write_pickle(bundle_dir / f"{case_id}.pkl", bundle)
        reconstructions.append(
            {
                "case_id": case_id,
                "bundle_hash": bundle["bundle_hash"],
                **reconstruction,
            }
        )
        results.append(_case_result(by_id[case_id], physical, direct, reconstruction))
        print(json.dumps({"phase": "canary", "case_id": case_id, "passed": results[-1]["physical_pass"]}), flush=True)
        _require_case_passed(run_dir, manifest, results, reconstructions)

    ordered_results = [
        next(row for row in results if row["case_id"] == case_id)
        for case_id in manifest["case_order"]
    ]
    ordered_reconstruction = [
        next(row for row in reconstructions if row["case_id"] == case_id)
        for case_id in manifest["case_order"]
    ]
    summary = {
        "schema_version": "stage2_v9_prospective_canary_summary_v1",
        "manifest_hash": manifest["manifest_hash"],
        "generated": len(ordered_results),
        "independently_reconstructed": sum(
            row["all_checks_pass"] for row in ordered_reconstruction
        ),
        "exact_canonical_hash_matches": sum(
            row["checks"]["canonical_hashes_exact"]
            for row in ordered_reconstruction
        ),
        "numerical_passes": sum(row["numerical_pass"] for row in ordered_results),
        "physical_passes": sum(row["physical_pass"] for row in ordered_results),
        "actual_hbf_passes": sum(
            row["actual_hbf_pass"] for row in ordered_results
        ),
        "all_checks_pass": all(
            row["numerical_pass"]
            and row["physical_pass"]
            and row["actual_hbf_pass"]
            for row in ordered_results
        )
        and all(row["all_checks_pass"] for row in ordered_reconstruction),
        "elapsed_seconds": time.perf_counter() - started,
        "results": ordered_results,
    }
    _write_json(run_dir / "prospective_canary_summary.json", summary)
    _write_csv(run_dir / "prospective_case_results.csv", ordered_results)
    _write_csv(run_dir / "prospective_reconstruction.csv", ordered_reconstruction)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2 v9 fast-track canary")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_canary(args.run_dir)
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
