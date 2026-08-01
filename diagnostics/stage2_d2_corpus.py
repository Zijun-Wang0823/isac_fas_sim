from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
from typing import Any, Iterable

import numpy as np

from diagnostics.stage2_basis_stability import (
    ROOT,
    build_corpus_manifest,
    file_sha256,
    jsonable,
    load_case,
    value_hash,
)


SOURCE_COMMIT = "27cd96c5aff10bf86aa2dfe4599ec4790cd0d009"
SOURCE_BRANCH = "codex/stage2-step47-svd-forensic"
OUTPUT_BRANCH = "codex/stage2-d2-static-scaling-audit"
CHECKPOINT_011 = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260728_identity_stage2_medium_pilot_011_020_retry01"
    / "update_011/checkpoint_011"
)
RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260731_stage2_d2_static_scaling_audit"
)
REPORT_DIR = ROOT / "docs/releases"
REPORT_PATHS = {
    "markdown": REPORT_DIR / "layer1_stage2_d2_static_scaling_audit.md",
    "summary": REPORT_DIR / "layer1_stage2_d2_static_scaling_audit_summary.json",
    "manifest": REPORT_DIR / "layer1_stage2_d2_corpus_manifest.json",
    "cases": REPORT_DIR / "layer1_stage2_d2_case_results.csv",
    "identity": REPORT_DIR / "layer1_stage2_d2_identity_comparison.csv",
    "failures": REPORT_DIR / "layer1_stage2_d2_failure_cases.csv",
    "repeatability": REPORT_DIR / "layer1_stage2_d2_repeatability.csv",
    "scaling": REPORT_DIR / "layer1_stage2_d2_scaling_statistics.csv",
    "contract": REPORT_DIR / "layer1_stage2_v9_candidate_contract.json",
}


def semantic_json_hash(value: Any) -> str:
    encoded = json.dumps(
        jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_pickle(path: Path) -> dict[str, Any]:
    payload = pickle.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise TypeError(f"expected a dictionary replay package: {path}")
    return payload


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _accepted_transition_packages() -> list[Path]:
    run = ROOT / "runs/layer1_continuous_16rf"
    roots = [
        run / "20260725_identity_stage2_update5_retry05/transition_packages",
        run / "20260725_identity_stage2_update6_retry04/transition_packages",
        run / "20260726_identity_stage2_update7_retry02/transition_packages",
        run / "20260726_identity_stage2_minipilot_008_010_retry02/update_008/transition_packages",
        run / "20260726_identity_stage2_minipilot_008_010_retry02/update_009/transition_packages",
        run / "20260726_identity_stage2_minipilot_008_010_retry02/update_010/transition_packages",
        run / "20260726_identity_stage2_resumed_update_010_retry01/update_010/transition_packages",
        run / "20260728_identity_stage2_medium_pilot_011_020_retry01/update_011/transition_packages",
        run / "20260728_identity_stage2_medium_pilot_011_020_retry01/update_012/transition_packages",
    ]
    paths = [path for root in roots for path in sorted(root.glob("*.pkl"))]
    expected_steps = list(range(16, 47))
    actual_steps = [int(read_pickle(path)["global_step"]) for path in paths]
    if actual_steps != expected_steps:
        raise RuntimeError(
            "accepted transition package sequence is incomplete: "
            f"{actual_steps}"
        )
    return paths


def _baseline_from_audit(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "available": True,
        "hbf_status": audit.get("full_covariance_final_status"),
        "stage2_status": audit.get("full_covariance_stage2_status"),
        "stage2_objective": audit.get("stage2_objective_value"),
        "sensing_utility": audit.get("sensing_utility_hbf"),
        "sensing_by_object": audit.get("q_abs_hbf_by_object"),
        "q_rel_by_object": audit.get("q_rel_hbf_by_object"),
        "total_power_w": audit.get("factorized_hbf_power_w"),
        "power_by_rb_w": audit.get("reconstructed_rf_power_by_rb_w"),
        "rate_per_user_bps": audit.get("actual_rate_bps"),
        "rate_target_margin_bps": audit.get("rate_target_margin_bps"),
        "gamma_margin_w": audit.get("factorized_hbf_gamma_margin_w"),
        "gamma_fraction": audit.get("factorized_hbf_gamma_fraction"),
        "active_rate_fraction": audit.get("active_user_rate_target_fraction"),
        "minimum_covariance_eigenvalue": audit.get(
            "raw_stage2_candidate_minimum_eigenvalue"
        ),
        "factorization_valid": audit.get("factorization_valid"),
        "actual_hbf_reward_authority": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
    }


def _reduced_fd_hash(audit: dict[str, Any]) -> str:
    names = (
        "m3_analog_hash",
        "desired_m3_w",
        "rhs_m3_w",
        "required_zeta_m3",
        "normalized_gamma_margin_m3",
        "normalized_deficit_m3",
        "m3_design_warm_start_normalized_slack",
        "m3_certificate_power_w",
    )
    return value_hash({name: audit.get(name) for name in names})


def _transition_candidates() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    for path in _accepted_transition_packages():
        payload = read_pickle(path)
        exported = payload["exported_transition"]
        attempts = list(exported.get("stage2_canonical_attempts", []))
        normal_audits = list(payload.get("full_m4_hbf_audits", []))
        provenance = list(payload.get("interval_provenance", []))
        unit_id = (
            f"U{int(payload['update']):02d}_"
            f"G{int(payload['global_step']):03d}_T{int(payload['transition_index']):02d}"
        )
        case_ids: list[str] = []
        for call_order, attempt in enumerate(attempts):
            interval = int(attempt.get("fast_interval", -1))
            switching = interval < 0 or bool(attempt.get("solver_scope"))
            suffix = "SW" if switching else f"I{interval}"
            case_id = f"{unit_id}_{suffix}"
            baseline = {"available": False, "reason": "not_persisted"}
            physical = None
            channel = None
            schedule = None
            reduced = None
            if not switching and interval < len(normal_audits):
                baseline = _baseline_from_audit(normal_audits[interval])
                reduced = _reduced_fd_hash(normal_audits[interval])
                if interval < len(provenance):
                    physical = provenance[interval].get("physical_state_hash")
                    channel = provenance[interval].get("channel_hash")
                    schedule = provenance[interval].get("schedule_hash")
            if switching:
                physical = value_hash(
                    payload["pre_state_hash"],
                    attempt.get("solver_scope"),
                    attempt["canonical_data_hash"],
                )
                reduced = value_hash(
                    "switching_service_reduced_fd_not_independently_persisted",
                    attempt["canonical_data_hash"],
                )
            dimensions = {
                name: attempt.get(name)
                for name in (
                    "matrix_shape",
                    "matrix_nnz",
                    "variable_count",
                    "equality_count",
                    "inequality_count",
                    "soc_sizes",
                    "psd_cone_sizes",
                    "exponential_cone_count",
                )
            }
            cases.append(
                {
                    "case_id": case_id,
                    "unit_id": unit_id,
                    "kind": "transition_action",
                    "source_group": (
                        "steps_44_46"
                        if int(payload["global_step"]) >= 44
                        else "accepted_updates_5_11"
                    ),
                    "role": "switching/service" if switching else "normal",
                    "source_path": relative(path),
                    "source_file_sha256": file_sha256(path),
                    "update": int(payload["update"]),
                    "global_step": int(payload["global_step"]),
                    "transition_index": int(payload["transition_index"]),
                    "fast_interval": interval,
                    "call_order": int(call_order),
                    "solver_role_identity": (
                        str(attempt.get("solver_scope"))
                        if switching
                        else "normal_stage2"
                    ),
                    "physical_input_hash": physical,
                    "channel_hash": channel,
                    "schedule_hash": schedule,
                    "reduced_fd_hash": reduced,
                    "canonical_identity_hash": attempt[
                        "canonical_data_hash"
                    ],
                    "canonical_hash_semantics": "persisted_v8_canonical_identity",
                    "dimensions": dimensions,
                    "identity_solver_result": (
                        baseline.get("stage2_status")
                        if baseline.get("available")
                        else "NOT_PERSISTED"
                    ),
                    "persisted_identity_result": baseline,
                    "complete_replay_available": True,
                    "replay_contract": "exact_continuation_and_executed_action",
                    "source_transition_hash": exported.get("transition_hash"),
                }
            )
            case_ids.append(case_id)
        units.append(
            {
                "unit_id": unit_id,
                "kind": "transition_action",
                "source_path": relative(path),
                "case_ids": case_ids,
            }
        )
    return cases, units


def _basis_identity_rows() -> dict[str, dict[str, Any]]:
    path = REPORT_DIR / "stage2_production_basis_case_table.csv"
    selected: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["mode"] != "identity_zero_slack":
                continue
            selected.setdefault(row["case_id"], row)
    return selected


def _direct_candidates() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tracked_rows = _basis_identity_rows()
    locators = {
        row["case_id"]: row
        for row in build_corpus_manifest()["cases"]
        if row["case_id"] in tracked_rows
    }
    cases: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    for source_id in sorted(tracked_rows):
        if source_id not in locators:
            raise RuntimeError(f"tracked direct case is unavailable: {source_id}")
        tracked = tracked_rows[source_id]
        locator = dict(locators[source_id])
        hashes = json.loads(tracked["canonical_hashes"])
        case_id = f"BASIS_{source_id}"
        source_case = load_case(locator)
        source_audit = dict(
            getattr(source_case.get("stored_hbf"), "audit", {}) or {}
        )
        baseline = (
            _baseline_from_audit(source_audit)
            if source_case.get("stored_hbf") is not None
            else {"available": False, "reason": "exact_input_has_no_result"}
        )
        cases.append(
            {
                "case_id": case_id,
                "unit_id": case_id,
                "kind": "direct",
                "source_group": "tracked_stage2_regression_corpus",
                "role": (
                    "historical failure"
                    if source_id in {"F", "C", "H01", "H12"}
                    else "normal"
                ),
                "source_case_id": source_id,
                "source_path": locator["source_path"],
                "source_file_sha256": locator["source_file_sha256"],
                "physical_input_hash": locator.get("physical_state_hash"),
                "channel_hash": locator.get("channel_hash"),
                "schedule_hash": locator.get("schedule_hash"),
                "reduced_fd_hash": locator.get("solver_input_hash"),
                "canonical_identity_hash": hashes[0],
                "canonical_hash_semantics": "persisted_identity_basis_replay",
                "dimensions": {"matrix_shape": [16958, 8209]},
                "identity_solver_result": tracked["statuses"],
                "persisted_identity_result": baseline,
                "complete_replay_available": True,
                "replay_contract": "stored_direct_stage2_inputs",
                "direct_locator": locator,
            }
        )
        units.append(
            {
                "unit_id": case_id,
                "kind": "direct",
                "case_ids": [case_id],
            }
        )

    step47_manifest = json.loads(
        (REPORT_DIR / "layer1_stage2_step47_replay_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    step47_summary = json.loads(
        (REPORT_DIR / "layer1_stage2_step47_svd_forensic_summary.json").read_text(
            encoding="utf-8"
        )
    )
    locator = dict(step47_manifest["cases"][0])
    case_id = "STEP47"
    cases.append(
        {
            "case_id": case_id,
            "unit_id": case_id,
            "kind": "direct",
            "source_group": "step47_exact_failure",
            "role": "historical failure",
            "source_case_id": locator["case_id"],
            "source_path": locator["source_path"],
            "source_file_sha256": locator["source_file_sha256"],
            "physical_input_hash": locator.get("physical_state_hash"),
            "channel_hash": locator.get("channel_hash"),
            "schedule_hash": locator.get("schedule_hash"),
            "reduced_fd_hash": locator.get("solver_input_hash"),
            "canonical_identity_hash": step47_summary[
                "canonical_determinism"
            ]["canonical_data_hash"],
            "canonical_hash_semantics": "comprehensive_semantic_v1",
            "dimensions": {
                "matrix_shape": step47_summary["matrix_forensics"][
                    "matrix_shape"
                ],
                "matrix_nnz": step47_summary["matrix_forensics"][
                    "matrix_nnz"
                ],
            },
            "identity_solver_result": "PanicException: SVD error: SVD(1)",
            "persisted_identity_result": {
                "available": False,
                "reason": "identity_coordinate_failure",
            },
            "complete_replay_available": True,
            "replay_contract": "stored_exact_failed_step47_inputs",
            "direct_locator": locator,
        }
    )
    units.append(
        {"unit_id": case_id, "kind": "direct", "case_ids": [case_id]}
    )
    return cases, units


def _metadata_only_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    medium = json.loads(
        (REPORT_DIR / "layer1_identity_stage2_medium_pilot_011_020_summary.json").read_text(
            encoding="utf-8"
        )
    )
    for item in medium["latest_frozen_panel"]["rows"]:
        for interval in range(2):
            rows.append(
                {
                    "case_id": (
                        f"FROZEN_STATE{int(item['evaluation_state_id'])}_I{interval}"
                    ),
                    "source_group": "latest_frozen_panel",
                    "role": "frozen",
                    "source_artifact": (
                        "docs/releases/layer1_identity_stage2_medium_pilot_011_020_summary.json"
                    ),
                    "physical_input_hash": item.get("placement_hash"),
                    "complete_replay_available": False,
                    "exclusion_reason": (
                        "persisted aggregate metrics lack channel, schedule, reduced-FD, "
                        "fixed-reference, and direct Stage-2 input objects"
                    ),
                }
            )
    heldout_path = REPORT_DIR / "layer1_heldout_physical_endpoint_007_010.csv"
    with heldout_path.open(newline="", encoding="utf-8") as handle:
        heldout = [row for row in csv.DictReader(handle) if row["checkpoint"] == "10"]
    for item in heldout:
        for interval in range(2):
            rows.append(
                {
                    "case_id": f"HELDOUT_STATE{item['state_id']}_I{interval}",
                    "source_group": "fixed_eight_state_heldout_endpoint_panel",
                    "role": "held-out",
                    "source_artifact": relative(heldout_path),
                    "physical_input_hash": item.get("placement_hash"),
                    "complete_replay_available": False,
                    "exclusion_reason": (
                        "persisted endpoint row has physical metrics but no complete "
                        "channel, schedule, reduced-FD, or Stage-2 reconstruction payload"
                    ),
                }
            )
    return rows


def _deduplication_key(row: dict[str, Any]) -> tuple[Any, ...]:
    values = (
        row.get("physical_input_hash"),
        row.get("schedule_hash"),
        row.get("reduced_fd_hash"),
        row.get("canonical_identity_hash"),
        row.get("solver_role_identity", "direct_stage2"),
    )
    if any(value is None for value in values):
        return (*values, row["case_id"])
    return values


def build_d2_corpus_manifest() -> dict[str, Any]:
    direct, direct_units = _direct_candidates()
    transition, transition_units = _transition_candidates()
    discovered = sorted(
        [*direct, *transition],
        key=lambda row: (
            0 if row["case_id"] == "STEP47" else 1,
            row["source_group"],
            row.get("update", -1),
            row.get("global_step", -1),
            row.get("call_order", -1),
            row["case_id"],
        ),
    )
    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen: dict[tuple[Any, ...], str] = {}
    for row in discovered:
        key = _deduplication_key(row)
        if key in seen:
            duplicates.append(
                {
                    "case_id": row["case_id"],
                    "duplicate_of": seen[key],
                    "deduplication_key_hash": value_hash(key),
                }
            )
            continue
        seen[key] = row["case_id"]
        copied = dict(row)
        copied["deduplication_key_hash"] = value_hash(key)
        unique.append(copied)
    unique_ids = {row["case_id"] for row in unique}
    units = []
    for unit in [*direct_units, *transition_units]:
        selected = [case for case in unit["case_ids"] if case in unique_ids]
        if selected:
            units.append({**unit, "case_ids": selected})
    metadata_only = _metadata_only_cases()
    payload = {
        "schema_version": "stage2_d2_static_scaling_corpus_manifest_v1",
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": OUTPUT_BRANCH,
        "discovery_rule": (
            "tracked basis-stability identity corpus; tracked accepted Update "
            "5-11 and unconsumed step44-46 replay packages; exact step47 "
            "forensic manifest; tracked frozen and held-out metadata"
        ),
        "deduplication_rule": (
            "physical input hash + schedule hash + reduced-FD hash + canonical "
            "identity hash + solver-role identity"
        ),
        "discovered_replay_candidate_count": len(discovered),
        "unique_replayable_case_count": len(unique),
        "metadata_only_case_count": len(metadata_only),
        "excluded_case_count": len(metadata_only),
        "duplicate_count": len(duplicates),
        "cases": unique,
        "units": units,
        "duplicates": duplicates,
        "metadata_only_cases": metadata_only,
        "required_coverage": {
            "step47_present": any(row["case_id"] == "STEP47" for row in unique),
            "historical_F_present": any(
                row["case_id"] == "BASIS_F" for row in unique
            ),
            "updates_5_11_global_steps": sorted(
                {
                    row["global_step"]
                    for row in unique
                    if row.get("source_group") == "accepted_updates_5_11"
                }
            ),
            "steps_44_46": sorted(
                {
                    row["global_step"]
                    for row in unique
                    if row.get("source_group") == "steps_44_46"
                }
            ),
        },
        "manifest_frozen_before_d2": True,
        "cases_added_after_d2": 0,
        "cases_removed_after_d2": 0,
    }
    payload["manifest_hash"] = semantic_json_hash(payload)
    return payload


def case_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case_id"]: row for row in manifest["cases"]}


def unit_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["unit_id"]: row for row in manifest["units"]}


def objective_quality_gate(
    candidate: float | None, baseline: float | None
) -> dict[str, Any]:
    if candidate is None or baseline is None:
        return {
            "available": False,
            "passes": None,
            "threshold": None,
            "difference": None,
        }
    candidate_value = float(candidate)
    baseline_value = float(baseline)
    threshold = max(0.01, 0.05 * max(abs(baseline_value), 1.0e-12))
    difference = candidate_value - baseline_value
    return {
        "available": True,
        "passes": bool(candidate_value >= baseline_value - threshold),
        "threshold": float(threshold),
        "difference": float(difference),
        "absolute_difference": abs(float(difference)),
        "relative_difference": float(difference)
        / max(abs(baseline_value), 1.0e-12),
    }


def fixed_v9_candidate_contract(*, audit_passed: bool) -> dict[str, Any]:
    contract = {
        "schema_version": "stage2_v9_candidate_contract_v1",
        "candidate_eligible": bool(audit_passed),
        "numerical_schema_name": "mode_specific_v9_scaled_identity",
        "basis_name": "identity_zero_slack_static_block_equilibrated",
        "production_installed": False,
        "physical_covariance_basis": "unchanged_identity_zero_slack",
        "mathematical_objective_and_constraints": "unchanged",
        "column_rule": (
            "clip(1/sqrt(max(||[A_:j,c_j]||2,1e-12)),1e-6,1e6)"
        ),
        "row_rule": (
            "one positive scalar per complete cone/equality label: "
            "clip(1/sqrt(max(median_positive(||[(A D)_i,b_i]||2),"
            "1e-12)),1e-6,1e6)"
        ),
        "constants": {
            "norm_floor": 1.0e-12,
            "scale_minimum": 1.0e-6,
            "scale_maximum": 1.0e6,
        },
        "variable_mapping": "x = D z",
        "slack_mapping": "s_scaled = E s",
        "objective_mapping": "c^T x = (D c)^T z",
        "cone_contract": "uniform positive scaling within every complete block",
        "per_case_diagnostics": [
            "column_scale_hash",
            "row_scale_hash",
            "scaled_A_hash",
            "scaled_b_hash",
            "scaled_c_hash",
        ],
        "dynamic_basis_selection": False,
        "retry": False,
        "fallback": False,
        "result_dependent_selection": False,
        "hard_postchecks": "all existing transformed, original, factorization, and actual-HBF gates",
        "checkpoint_011_metadata_modified": False,
        "migrated_checkpoint_created": False,
    }
    contract["candidate_contract_hash"] = semantic_json_hash(contract)
    return contract
