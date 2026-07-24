from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any, Callable
import warnings

import numpy as np

from core.continuous_ports import continuous_positions_to_coordinates
from envs.protocol_env import _stable_array_hash
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)
from solvers.hbf_hardware import (
    HBFAnalogParameters,
    build_available_array_view,
)
from solvers import hbf_full_covariance

from diagnostics.stage2_conditioning_forensics import (
    canonical_problem_summary,
    gram_basis_diagnostics,
    phase1_anchor_summary,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_soft_fairness_updates_005_006_retry03"
    / "failed_transitions"
    / "failure_000"
    / "full_replay_package.pkl"
)
DEFAULT_CONTROL = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_interval_repair"
    / "solver_inputs"
    / "failure_A"
    / "exact_solver_input.pkl"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_stage2_conditioning_forensics_repair"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exact Stage-2 conditioning forensics without training"
    )
    parser.add_argument("--failure-package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--control-input", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (list, tuple, dict, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _value_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _stage2_tolerances(preservation: Any) -> dict[str, Any]:
    names = (
        "full_covariance_solver_tolerance",
        "full_covariance_post_constraint_normalized_tolerance",
        "full_covariance_negative_eigenvalue_absolute_tolerance",
        "full_covariance_negative_eigenvalue_relative_tolerance",
        "full_covariance_physical_budget_abs_tolerance_w",
        "full_covariance_physical_budget_rel_tolerance",
        "full_covariance_power_consistency_abs_tolerance_w",
        "full_covariance_power_consistency_rel_tolerance",
        "full_covariance_global_reconstruction_tolerance",
        "full_covariance_functional_reconstruction_tolerance",
        "m4_gram_whitening_residual_tolerance",
        "m4_gram_power_identity_tolerance",
        "m4_phase1_slack_tolerance",
    )
    return {name: getattr(preservation, name) for name in names}


def _current_case(
    package: dict[str, Any],
    interval: int,
) -> tuple[dict[str, Any], Callable[[Any, str | None], Any]]:
    snapshot = package["post_failure_environment_snapshot"]
    record = package["fast_records"][interval]
    config = snapshot["scheduler_state"]["config"]
    positions = snapshot["current_positions_meters"]
    view = build_available_array_view(
        config,
        continuous_positions_meters=positions,
        coordinates=continuous_positions_to_coordinates(positions, config),
    )
    stored_hbf = record["realized_gap"].hbf_result
    fixed_parameters = HBFAnalogParameters(
        stored_hbf.phase_rad.copy(),
        stored_hbf.delay_s.copy(),
        stored_hbf.group_to_rf.copy(),
    )
    reference_hash = record["fixed_sensing_reference"][
        "sensing_fixed_reference_hash"
    ]
    fixed_reference = next(
        value
        for value in snapshot["fixed_sensing_reference_cache"].values()
        if value.reference_hash == reference_hash
    )

    def execute(preservation: Any, _: str | None) -> Any:
        return realized_hbf_gap_and_metrics(
            record["channel"],
            record["fd_result"],
            record["schedule"],
            config,
            available_array_view=view,
            hbf_preservation_config=preservation,
            qos_target_bps=snapshot["frozen_qos_target_bps"],
            gamma_min=snapshot["gamma_min"],
            sensing_weights=np.ones(
                (config.num_objects, config.num_rb), dtype=float
            ),
            fixed_analog_parameters=fixed_parameters,
            fixed_sensing_reference=fixed_reference,
        )

    channel_hash = _stable_array_hash(record["channel"].h, record["channel"].a)
    schedule_hash = _stable_array_hash(
        record["schedule"].M_c.astype(np.int8),
        record["schedule"].M_s.astype(np.int8),
    )
    identity = {
        "source": "failed_update5_third_transition_exact_saved_fast_interval",
        "interval": interval,
        "state_observation_hash": package["state_observation_hash"],
        "physical_state_hash": record["physical_state_hash"],
        "placement_hash": record["placement_hash"],
        "channel_hash": record["channel_hash"],
        "channel_hash_recomputed": channel_hash,
        "schedule_hash": record["schedule_hash"],
        "schedule_hash_recomputed": schedule_hash,
        "hashes_match": bool(
            channel_hash == record["channel_hash"]
            and schedule_hash == record["schedule_hash"]
        ),
        "policy_rng_state_hash": _value_hash(package["policy_rng_state"]),
        "numpy_rng_state_hash": _value_hash(package["numpy_rng_state"]),
        "python_rng_state_hash": _value_hash(package["python_rng_state"]),
        "sampled_action_hash": _value_hash(
            {
                "stay": package["sampled_stay"],
                "duration": package["sampled_duration"],
                "position_action": package["position_action"],
                "projected_placement": package["projected_physical_placement"],
            }
        ),
        "analog_hash": (stored_hbf.audit or {}).get("m4_analog_hash"),
        "active_users": np.flatnonzero(
            np.any(record["schedule"].M_c, axis=0)
        ).tolist(),
        "scheduled_rb_user_pairs": np.argwhere(
            record["schedule"].M_c
        ).tolist(),
        "retained_fd_dimension_by_rb": [
            int(basis.shape[1]) for basis in record["fd_result"].reduced_bases
        ],
        "solver_input_finite": bool(
            np.all(np.isfinite(record["channel"].h))
            and np.all(np.isfinite(record["channel"].a))
            and np.all(np.isfinite(stored_hbf.F_RF_by_rb))
        ),
        "stored_fast_reward": record["fast_reward"],
        "stored_hbf_sensing_utility": (stored_hbf.audit or {}).get(
            "sensing_utility_hbf"
        ),
    }
    return {
        "identity": identity,
        "analog": stored_hbf.F_RF_by_rb,
        "communication": record["channel"].h,
        "sensing": record["channel"].a,
        "preservation": snapshot["hbf_preservation_config"],
        "tolerances": _stage2_tolerances(
            snapshot["hbf_preservation_config"]
        ),
    }, execute


def _control_case(
    path: Path,
) -> tuple[dict[str, Any], Callable[[Any, str | None], Any]]:
    payload = pickle.loads(path.read_bytes())

    def execute(preservation: Any, _: str | None) -> Any:
        return realized_hbf_gap_and_metrics(
            payload["channel"],
            payload["fd_result"],
            payload["schedule"],
            payload["config"],
            available_array_view=payload["available_array_view"],
            hbf_preservation_config=preservation,
            qos_target_bps=payload["qos_target_bps"],
            gamma_min=payload["gamma_min"],
            sensing_weights=payload["sensing_weights"],
        )

    identity = {
        "source": "historical_exact_solver_input_failure_A_stable_validation",
        "requested_interval_identity": payload["requested_interval_identity"],
        "solver_input_sha256": _file_sha256(path),
        **payload["hashes_asserted_before_hbf"],
        "active_users": np.flatnonzero(
            np.any(payload["schedule"].M_c, axis=0)
        ).tolist(),
        "scheduled_rb_user_pairs": np.argwhere(
            payload["schedule"].M_c
        ).tolist(),
        "retained_fd_dimension_by_rb": [
            int(basis.shape[1])
            for basis in payload["fd_result"].reduced_bases
        ],
        "solver_input_finite": bool(
            np.all(np.isfinite(payload["channel"].h))
            and np.all(np.isfinite(payload["channel"].a))
        ),
    }
    return {
        "identity": identity,
        "analog": None,
        "communication": payload["channel"].h,
        "sensing": payload["channel"].a,
        "preservation": payload["hbf_preservation_config"],
        "tolerances": _stage2_tolerances(
            payload["hbf_preservation_config"]
        ),
    }, execute


def _result_summary(realized: Any, caught: list[warnings.WarningMessage]) -> dict[str, Any]:
    result = realized.hbf_result
    audit = dict(result.audit or {})
    attempts = audit.get("stage2_candidate_attempts") or []
    return {
        "hbf_status": result.status,
        "full_covariance_final_status": audit.get(
            "full_covariance_final_status"
        ),
        "full_covariance_stage1_status": audit.get(
            "full_covariance_stage1_status"
        ),
        "full_covariance_stage2_status": audit.get(
            "full_covariance_stage2_status"
        ),
        "primary_stage2_status": audit.get("primary_stage2_status"),
        "failure_reason": audit.get("failure_reason"),
        "stage2_parameterization_used": audit.get(
            "m4_stage2_parameterization_used"
        ),
        "stage2_primary_warm_start": audit.get("stage2_primary_warm_start"),
        "stage2_solver_options": audit.get("stage2_solver_options"),
        "stage2_candidate_attempt_count": audit.get(
            "stage2_candidate_attempt_count"
        ),
        "stage2_candidate_attempts": attempts,
        "stage2_solve_time": audit.get("stage2_solve_time"),
        "factorized_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "active_user_rate_target_fraction": audit.get(
            "active_user_rate_target_fraction"
        ),
        "raw_covariance_power_valid": audit.get("raw_covariance_power_valid"),
        "factorized_hbf_power_valid": audit.get(
            "post_factorization_power_valid"
        ),
        "factorization_valid": audit.get("factorization_valid"),
        "actual_hbf_reward_authority_confirmed": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
        "raw_covariance_power_w": audit.get("raw_covariance_power_w"),
        "factorized_hbf_power_w": audit.get("factorized_hbf_power_w"),
        "sensing_utility_hbf": audit.get("sensing_utility_hbf"),
        "q_abs_min": audit.get("sensing_q_abs_hbf_min"),
        "q_abs_mean": audit.get("sensing_q_abs_hbf_mean"),
        "q_rel_by_object": audit.get("sensing_q_rel_hbf_by_object"),
        "invalid_log2_warning_count": sum(
            "log2" in str(item.message).lower() for item in caught
        ),
        "warning_count": len(caught),
    }


def _run_probe(
    *,
    case_name: str,
    execute: Callable[[Any, str | None], Any],
    preservation: Any,
    parameterization: str,
    profile: str | None,
    estimate_singular_values: bool,
) -> dict[str, Any]:
    configured = replace(
        preservation,
        m4_stage2_parameterization=parameterization,
        full_covariance_fallback_on_numerical_error=False,
    )
    canonical: dict[str, Any] = {}
    phase1_anchors: list[dict[str, Any]] = []
    original_solve = hbf_full_covariance.solve_problem_with_advisory_capture

    def instrumented_solve(
        problem: Any,
        *,
        solver: str,
        warm_start: bool,
        phase: str,
        attempt_identifier: str,
        solve_kwargs: dict[str, Any],
    ) -> Any:
        if phase == "stage2" and not canonical:
            canonical.update(
                canonical_problem_summary(
                    problem,
                    solver=solver,
                    estimate_singular_values=estimate_singular_values,
                )
            )
            canonical.update(
                {
                    "warm_start": bool(warm_start),
                    "attempt_identifier": attempt_identifier,
                    "solver_options": dict(solve_kwargs),
                    "warm_start_variable_hash": _value_hash(
                        [
                            None
                            if variable.value is None
                            else np.asarray(variable.value)
                            for variable in problem.variables()
                        ]
                    ),
                }
            )
        try:
            return original_solve(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        finally:
            if phase in {"m4_stage1", "phase1a"}:
                phase1_anchors.append(
                    {
                        "phase": phase,
                        "attempt_identifier": attempt_identifier,
                        "solver": solver,
                        "warm_start": bool(warm_start),
                        **phase1_anchor_summary(problem),
                        "anchor_hash": _value_hash(
                            [
                                None
                                if variable.value is None
                                else np.asarray(variable.value)
                                for variable in problem.variables()
                            ]
                        ),
                    }
                )

    previous_profile = hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE
    hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE = profile
    hbf_full_covariance.solve_problem_with_advisory_capture = instrumented_solve
    started = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            realized = execute(configured, profile)
    finally:
        hbf_full_covariance.solve_problem_with_advisory_capture = original_solve
        hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE = previous_profile
    return {
        "case": case_name,
        "requested_parameterization": parameterization,
        "profile": "production" if profile is None else profile,
        "runtime_seconds": time.perf_counter() - started,
        "canonical": canonical,
        "phase1_anchors": phase1_anchors,
        "result": _result_summary(realized, caught),
    }


def main() -> None:
    args = parse_args()
    package_path = args.failure_package.resolve()
    control_path = args.control_input.resolve()
    output = args.output_dir.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite forensic output: {output}")
    output.mkdir(parents=True, exist_ok=args.resume)
    package = pickle.loads(package_path.read_bytes())
    cases: dict[str, tuple[dict[str, Any], Callable[[Any, str | None], Any]]] = {
        "F": _current_case(package, 1),
        "S": _current_case(package, 0),
        "C": _control_case(control_path),
    }
    identities = {
        "failure_package_sha256": _file_sha256(package_path),
        "control_input_sha256": _file_sha256(control_path),
        "cases": {name: data["identity"] for name, (data, _) in cases.items()},
        "policy_updates": 0,
        "checkpoint_005_created": False,
    }
    _write_json(output / "case_identities.json", identities)

    gram_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for name in ("F", "S"):
        data, _ = cases[name]
        per_gram, per_coefficient = gram_basis_diagnostics(
            data["analog"],
            data["communication"],
            data["sensing"],
            relative_eigenvalue_floor=(
                data["preservation"].m4_gram_eigenvalue_floor_relative
            ),
        )
        gram_rows.extend({"case": name, **row} for row in per_gram)
        coefficient_rows.extend(
            {"case": name, **row} for row in per_coefficient
        )
    _write_csv(output / "gram_basis_by_rb.csv", gram_rows)
    _write_csv(output / "transformed_coefficients.csv", coefficient_rows)

    probes: list[dict[str, Any]] = []
    for name, (data, execute) in cases.items():
        for parameterization in (
            GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        ):
            probe_path = output / (
                f"{name}_{parameterization}_production.json"
            )
            if args.resume and probe_path.is_file():
                probe = json.loads(probe_path.read_text(encoding="utf-8"))
            else:
                probe = _run_probe(
                    case_name=name,
                    execute=execute,
                    preservation=data["preservation"],
                    parameterization=parameterization,
                    profile=None,
                    estimate_singular_values=name == "F",
                )
            probes.append(probe)
            _write_json(probe_path, probe)

    f_data, f_execute = cases["F"]
    for profile in (
        "cold_equilibrated_qdldl_v1",
        "cold_equilibrated_faer_no_chordal_v1",
        "cold_no_equilibration_faer_no_chordal_v1",
    ):
        probe_path = output / f"F_whitened_{profile}.json"
        if args.resume and probe_path.is_file():
            probe = json.loads(probe_path.read_text(encoding="utf-8"))
        else:
            probe = _run_probe(
                case_name="F",
                execute=f_execute,
                preservation=f_data["preservation"],
                parameterization=(
                    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
                ),
                profile=profile,
                estimate_singular_values=False,
            )
        probes.append(probe)
        _write_json(probe_path, probe)

    summary = {
        "schema_version": "stage2_conditioning_forensics_v1",
        "failure_package_sha256": _file_sha256(package_path),
        "control_input_sha256": _file_sha256(control_path),
        "case_count": len(cases),
        "probe_count": len(probes),
        "probes": probes,
        "gram_rows": len(gram_rows),
        "coefficient_rows": len(coefficient_rows),
        "maximum_whitened_amplification": max(
            (
                max(
                    row[
                        "whitened_to_orthonormal_spectral_norm_ratio"
                    ],
                    row[
                        "whitened_to_orthonormal_dynamic_range_ratio"
                    ],
                )
                for row in coefficient_rows
            ),
            default=0.0,
        ),
        "amplification_over_1e4_count": sum(
            row["amplification_over_1e4"] for row in coefficient_rows
        ),
        "policy_updates": 0,
        "optimizer_steps": 0,
        "checkpoint_005_created": False,
    }
    _write_json(output / "forensics_summary.json", summary)
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
