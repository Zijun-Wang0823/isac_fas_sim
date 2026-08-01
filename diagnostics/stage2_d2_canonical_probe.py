from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback
from typing import Any

import cvxpy as cp
import numpy as np

from diagnostics.stage2_basis_replay_worker import _minimum_scheduled
from diagnostics.stage2_basis_stability import load_case
from diagnostics.stage2_conditioning_forensics import (
    canonical_problem_identity,
    comprehensive_canonical_problem_summary,
)
from diagnostics.stage2_d2_corpus import case_index, write_json
from diagnostics.stage2_d2_audit_worker import _configured
from solvers import hbf_full_covariance
from solvers.codeword_gap import realized_hbf_gap_and_metrics


class CanonicalProbeComplete(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one direct-case Stage-2 canonical problem without solving it"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _baseline_margin(case: dict[str, Any]) -> dict[str, Any]:
    stored = case.get("stored_hbf")
    if stored is None:
        return {"available": False, "minimum_normalized_margin": None}
    audit = dict(stored.audit or {})
    gamma = _minimum_scheduled(
        audit.get("factorized_hbf_gamma_margin_w"), case["schedule"].M_c
    )
    power = (
        None
        if audit.get("factorized_hbf_power_w") is None
        else 1.0 - float(audit["factorized_hbf_power_w"])
    )
    rate_raw = audit.get("rate_target_margin_bps")
    rate = (
        None if rate_raw is None else np.asarray(rate_raw, dtype=float)
    )
    target = np.asarray(case["qos_target_bps"], dtype=float)
    active = np.any(np.asarray(case["schedule"].M_c, dtype=bool), axis=0)
    rate_margin = (
        None
        if rate is None or not np.any(active)
        else float(np.min(rate[active] / np.maximum(target[active], 1.0)))
    )
    psd = audit.get("raw_stage2_candidate_minimum_eigenvalue")
    values = [
        value
        for value in (gamma, power, rate_margin, psd)
        if value is not None and np.isfinite(float(value))
    ]
    return {
        "available": bool(values),
        "minimum_normalized_margin": None if not values else float(min(values)),
        "gamma_margin_w": gamma,
        "power_margin_w": power,
        "active_rate_normalized_margin": rate_margin,
        "minimum_covariance_eigenvalue": psd,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = case_index(manifest)[args.case_id]
    if entry["kind"] != "direct":
        raise ValueError("canonical probes are restricted to direct replay cases")
    case = load_case(entry["direct_locator"])
    original = hbf_full_covariance.solve_problem_with_advisory_capture
    captured: dict[str, Any] = {}

    def probe(
        problem: cp.Problem,
        *,
        solver: str,
        warm_start: bool,
        phase: str,
        attempt_identifier: str,
        solve_kwargs: dict[str, Any],
    ) -> Any:
        if phase != "stage2":
            return original(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        captured.update(
            {
                "legacy": canonical_problem_identity(problem, solver=solver),
                "comprehensive": comprehensive_canonical_problem_summary(
                    problem, solver=solver, estimate_singular_values=False
                ),
                "solver": solver,
                "solver_options": dict(solve_kwargs),
                "warm_start": bool(warm_start),
                "attempt_identifier": attempt_identifier,
            }
        )
        raise CanonicalProbeComplete(args.case_id)

    hbf_full_covariance.solve_problem_with_advisory_capture = probe
    exception = None
    try:
        realized_hbf_gap_and_metrics(
            case["channel"],
            case["fd_result"],
            case["schedule"],
            case["config"],
            available_array_view=case["available_array_view"],
            hbf_preservation_config=_configured(
                case["hbf_preservation_config"], "D2"
            ),
            qos_target_bps=case["qos_target_bps"],
            gamma_min=case["gamma_min"],
            sensing_weights=case["sensing_weights"],
            fixed_analog_parameters=case["fixed_analog_parameters"],
            fixed_sensing_reference=case["fixed_sensing_reference"],
        )
    except CanonicalProbeComplete:
        pass
    except BaseException as exc:
        exception = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        hbf_full_covariance.solve_problem_with_advisory_capture = original
    if not captured:
        raise RuntimeError(exception or "canonical probe did not reach Stage 2")
    expected_hash = entry["canonical_identity_hash"]
    actual_hash = captured["legacy"]["canonical_data_hash"]
    payload = {
        "schema_version": "stage2_d2_direct_canonical_probe_v1",
        "case_id": args.case_id,
        "expected_canonical_hash": expected_hash,
        "actual_canonical_hash": actual_hash,
        "canonical_hash_exact": actual_hash == expected_hash,
        "canonical": captured,
        "persisted_identity_margin": _baseline_margin(case),
        "stage2_solver_invocations": 0,
        "diagnostic_only": True,
        "exception": exception,
    }
    write_json(args.output, payload)
    return payload


def main() -> None:
    args = parse_args()
    payload = run_probe(args)
    print(
        json.dumps(
            {
                "case_id": payload["case_id"],
                "canonical_hash_exact": payload["canonical_hash_exact"],
                "dynamic_range": payload["canonical"]["comprehensive"][
                    "coefficient_magnitude"
                ]["dynamic_range"],
                "stage2_solver_invocations": 0,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
