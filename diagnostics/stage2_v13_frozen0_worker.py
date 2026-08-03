from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import traceback
from typing import Any

import clarabel
import numpy as np

from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics import stage2_v11_evaluation as v11
from diagnostics import stage2_v12_evaluation as v12
from diagnostics.identity_stage2_update5 import checkpoint_fingerprint
from diagnostics.identity_stage2_update6 import build_frozen_observations
from diagnostics.stage2_v12_migration import _load_target
from solvers import hbf_grouped_ttd
from solvers import stage2_scaled_identity as scaled
from solvers.hbf_communication_preservation import (
    resolve_hbf_algorithm_config,
    scaled_identity_v13_hbf_config,
)
from solvers.stage2_scaled_identity import Stage2ProductionRecorder
from train.continuous_stage1_common import semantic_value_sha256


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_HASH_KEYS = (
    "unscaled_A_semantic_hash",
    "unscaled_b_hash",
    "unscaled_c_hash",
    "stage2_cone_layout_hash",
    "stage2_column_scale_hash",
    "stage2_row_scale_hash",
    "stage2_scaled_A_semantic_hash",
    "stage2_scaled_b_hash",
    "stage2_scaled_c_hash",
)
NEW_FAILURE_TEXT = (
    "SolverError: Solver 'CLARABEL' failed. Try another solver, or solve with "
    "verbose=True for more information."
)
ORIGINAL_V12_CLASSIFIER = hbf_grouped_ttd.classify_v12_d1_fallback


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _exception_payload(exc: BaseException | None) -> dict[str, Any] | None:
    if exc is None:
        return None
    cls = type(exc)
    return {
        "class": cls.__name__,
        "qualified_class": f"{cls.__module__}.{cls.__qualname__}",
        "module": cls.__module__,
        "mro": [f"{item.__module__}.{item.__qualname__}" for item in cls.mro()],
        "repr": repr(exc),
        "str": str(exc),
        "cause": _exception_payload(exc.__cause__),
        "context": (
            None
            if exc.__context__ is exc.__cause__
            else _exception_payload(exc.__context__)
        ),
        "suppress_context": bool(exc.__suppress_context__),
        "traceback": "".join(
            traceback.format_exception(cls, exc, exc.__traceback__)
        ),
    }


def _canonical_forensic(record: dict[str, Any]) -> dict[str, Any]:
    matrix = record["unscaled_A"].tocsr()
    rhs = np.asarray(record["unscaled_b"], dtype=float)
    objective = np.asarray(record["unscaled_c"], dtype=float)
    scaled_matrix = record["scaled_A"].tocsr()
    scaled_rhs = np.asarray(record["scaled_b"], dtype=float)
    scaled_objective = np.asarray(record["scaled_c"], dtype=float)
    dims = record["cone_dims"]
    audit = dict(record.get("solve_audit", {}))
    return {
        "shape": [int(value) for value in matrix.shape],
        "nnz": int(matrix.nnz),
        "finite": bool(
            np.all(np.isfinite(matrix.data))
            and np.all(np.isfinite(rhs))
            and np.all(np.isfinite(objective))
            and np.all(np.isfinite(scaled_matrix.data))
            and np.all(np.isfinite(scaled_rhs))
            and np.all(np.isfinite(scaled_objective))
        ),
        "cone_sizes": {
            "zero": int(dims.zero),
            "nonnegative": int(dims.nonneg),
            "soc": [int(value) for value in dims.soc],
            "psd": [int(value) for value in dims.psd],
            "exponential": int(dims.exp),
            "power3d": [float(value) for value in dims.p3d],
        },
        "unscaled_ranges": {
            "A_min": float(np.min(matrix.data, initial=0.0)),
            "A_max": float(np.max(matrix.data, initial=0.0)),
            "b_min": float(np.min(rhs, initial=0.0)),
            "b_max": float(np.max(rhs, initial=0.0)),
            "c_min": float(np.min(objective, initial=0.0)),
            "c_max": float(np.max(objective, initial=0.0)),
        },
        "scaled_ranges": {
            "A_min": float(np.min(scaled_matrix.data, initial=0.0)),
            "A_max": float(np.max(scaled_matrix.data, initial=0.0)),
            "b_min": float(np.min(scaled_rhs, initial=0.0)),
            "b_max": float(np.max(scaled_rhs, initial=0.0)),
            "c_min": float(np.min(scaled_objective, initial=0.0)),
            "c_max": float(np.max(scaled_objective, initial=0.0)),
            "column_scale_min": float(np.min(record["column_scale"])),
            "column_scale_max": float(np.max(record["column_scale"])),
            "row_scale_min": float(np.min(record["row_scale"])),
            "row_scale_max": float(np.max(record["row_scale"])),
        },
        "hashes": {key: audit.get(key) for key in CANONICAL_HASH_KEYS},
        "raw_solver_status": audit.get("stage2_raw_solver_status"),
        "solver_options": copy.deepcopy(record.get("solver_options", {})),
    }


def _force_exact_d1_decision(
    audit: dict[str, Any],
    *,
    enabled: bool,
    fallback_already_attempted: bool = False,
) -> dict[str, Any]:
    decision = ORIGINAL_V12_CLASSIFIER(
        audit,
        enabled=enabled,
        fallback_already_attempted=fallback_already_attempted,
    )
    failure = str(audit.get("failure_reason", ""))
    structural = {
        key: value
        for key, value in decision["checks"].items()
        if key not in {"exception_type_exact", "exception_message_approved"}
    }
    exact_new_failure = failure == NEW_FAILURE_TEXT
    eligible = exact_new_failure and all(structural.values())
    return {
        "eligible": eligible,
        "reason": (
            "DIAGNOSTIC_EXACT_INSUFFICIENT_PROGRESS"
            if eligible
            else decision["reason"]
        ),
        "checks": {
            **structural,
            "diagnostic_exact_new_failure": exact_new_failure,
        },
    }


def run_worker(
    checkpoint: Path,
    *,
    update: int,
    output: Path,
    force_exact_d1: bool,
    production_v13: bool,
) -> dict[str, Any]:
    before = checkpoint_fingerprint(checkpoint)
    v11._load_target = _load_target
    bundle = v11._bundle(checkpoint, update)
    if production_v13:
        mode = scaled_identity_v13_hbf_config()
        resolved, metadata = resolve_hbf_algorithm_config(
            mode,
            use_hbf=bundle["env"].use_hbf,
            layer2_gap_input_mode=bundle["env"].config.layer2_gap_input_mode,
            system_config=bundle["env"].config,
            realized_gap_schema_version=bundle["env"].realized_gap_schema_version,
        )
        bundle["env"].hbf_preservation_config = resolved
        bundle["env"].hbf_algorithm_metadata = metadata
        bundle["env"].hbf_algorithm_hash = metadata["effective_hbf_algorithm_hash"]
        bundle["env"].hbf_mode_source = metadata["hbf_mode_source"]
        bundle["env"].canonical_hbf_algorithm_mode = metadata[
            "canonical_hbf_algorithm_mode"
        ]
        diagnostic.shared.HBF_MODE = mode
        diagnostic.EXPECTED_M4_HASH = metadata["effective_hbf_algorithm_hash"]
        diagnostic.EXPECTED_M4_SCHEMA = metadata["hbf_algorithm_hash_schema"]
    else:
        v12._configure_v12_evaluation()
    frozen, manifest = v11.prepare_frozen_panel(bundle["config"], bundle["env"])
    observations = build_frozen_observations(
        bundle["config"], bundle["encoder"], frozen, manifest["ordered_state_ids"]
    )
    observation = next(row for row in observations if int(row["state_id"]) == 0)
    policy = medium.policy_snapshot(bundle, observation)

    root_exceptions: list[dict[str, Any]] = []
    raw_solver_events: list[dict[str, Any]] = []
    captured_rows: list[dict[str, Any]] = []
    original_solve = scaled.solve_scaled_identity_clarabel
    original_clarabel_adapter = scaled.CLARABEL
    original_result_row = diagnostic.shared.result_row
    original_classifier = hbf_grouped_ttd.classify_v12_d1_fallback

    def capture_solve(*args: Any, **kwargs: Any) -> Any:
        try:
            return original_solve(*args, **kwargs)
        except BaseException as exc:
            root_exceptions.append(_exception_payload(exc) or {})
            raise

    class CapturingClarabelAdapter:
        def __init__(self) -> None:
            self._inner = original_clarabel_adapter()

        def solve_via_data(self, *args: Any, **kwargs: Any) -> Any:
            result = self._inner.solve_via_data(*args, **kwargs)
            raw_solver_events.append(
                {
                    "status_class": (
                        f"{type(result.status).__module__}."
                        f"{type(result.status).__qualname__}"
                    ),
                    "status_repr": repr(result.status),
                    "status_str": str(result.status),
                    "iterations": int(result.iterations),
                    "solve_time": float(result.solve_time),
                    "x_present": result.x is not None,
                    "z_present": result.z is not None,
                    "s_present": result.s is not None,
                    "x_finite": bool(
                        result.x is not None
                        and np.all(np.isfinite(np.asarray(result.x, dtype=float)))
                    ),
                    "z_finite": bool(
                        result.z is not None
                        and np.all(np.isfinite(np.asarray(result.z, dtype=float)))
                    ),
                    "s_finite": bool(
                        result.s is not None
                        and np.all(np.isfinite(np.asarray(result.s, dtype=float)))
                    ),
                    "primal_residual": float(result.r_prim),
                    "dual_residual": float(result.r_dual),
                    "primal_objective": float(result.obj_val),
                    "dual_objective": float(result.obj_val_dual),
                }
            )
            return result

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def capture_result_row(*args: Any, **kwargs: Any) -> dict[str, Any]:
        row = original_result_row(*args, **kwargs)
        captured_rows.append(copy.deepcopy(row))
        return row

    scaled.solve_scaled_identity_clarabel = capture_solve
    scaled.CLARABEL = CapturingClarabelAdapter
    diagnostic.shared.result_row = capture_result_row
    if force_exact_d1:
        hbf_grouped_ttd.classify_v12_d1_fallback = _force_exact_d1_decision

    evaluation_row: dict[str, Any] | None = None
    evaluation_exception: dict[str, Any] | None = None
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(
            stderr_buffer
        ), Stage2ProductionRecorder() as recorder:
            try:
                evaluation_row = diagnostic._physical_row(
                    bundle,
                    frozen[0],
                    state_id=0,
                    stage_name=(
                        f"v13_frozen0_checkpoint{update:03d}_diagnostic_d1"
                        if force_exact_d1
                        else f"v13_frozen0_checkpoint{update:03d}_d2"
                    ),
                    source_tree_hash="v13_preimplementation_forensic",
                )
            except Exception as exc:
                evaluation_exception = _exception_payload(exc)
        canonical = [_canonical_forensic(record) for record in recorder.records]
    finally:
        scaled.solve_scaled_identity_clarabel = original_solve
        scaled.CLARABEL = original_clarabel_adapter
        diagnostic.shared.result_row = original_result_row
        hbf_grouped_ttd.classify_v12_d1_fallback = original_classifier

    base = captured_rows[-1] if captured_rows else {}
    intervals = copy.deepcopy(base.get("hbf_interval_audit", []))
    after = checkpoint_fingerprint(checkpoint)
    payload = {
        "schema_version": "stage2_v13_frozen0_worker_v1",
        "mode": (
            "production_v13"
            if production_v13
            else "diagnostic_exact_d1"
            if force_exact_d1
            else "v12_d2_only"
        ),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_fingerprint_before": before,
        "checkpoint_fingerprint_after": after,
        "checkpoint_unchanged": before == after,
        "checkpoint_aggregate_identity": semantic_value_sha256(before),
        "update": int(update),
        "state_id": 0,
        "frozen_manifest": manifest,
        "clarabel_version": getattr(clarabel, "__version__", "unknown"),
        "python_version": sys.version,
        "observation": observation,
        "observation_hash": observation["observation_hash"],
        "policy": policy,
        "root_d2_events": root_exceptions,
        "raw_clarabel_events": raw_solver_events,
        "evaluation_exception": evaluation_exception,
        "evaluation_completed": evaluation_row is not None,
        "evaluation_row": evaluation_row,
        "captured_result_row": base,
        "interval_audits": intervals,
        "canonical_forensics": canonical,
        "captured_stdout": stdout_buffer.getvalue(),
        "captured_stderr": stderr_buffer.getvalue(),
        "captured_partial_reward_authoritative": False,
        "diagnostic_cases_are_training_transitions": False,
    }
    payload["semantic_result_hash"] = semantic_value_sha256(
        {
            "checkpoint": payload["checkpoint_aggregate_identity"],
            "observation_hash": payload["observation_hash"],
            "policy_action_hash": policy["action_hash"],
            "root_d2_events": root_exceptions,
            "raw_clarabel_events": raw_solver_events,
            "interval_audits": intervals,
            "canonical_forensics": canonical,
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, default=_jsonable), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force-exact-d1", action="store_true")
    parser.add_argument("--production-v13", action="store_true")
    args = parser.parse_args()
    if args.force_exact_d1 and args.production_v13:
        parser.error("--force-exact-d1 and --production-v13 are mutually exclusive")
    payload = run_worker(
        args.checkpoint.resolve(),
        update=args.update,
        output=args.output.resolve(),
        force_exact_d1=args.force_exact_d1,
        production_v13=args.production_v13,
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "mode": payload["mode"],
                "evaluation_completed": payload["evaluation_completed"],
                "root_d2_event_count": len(payload["root_d2_events"]),
                "interval_count": len(payload["interval_audits"]),
                "checkpoint_unchanged": payload["checkpoint_unchanged"],
            }
        )
    )


if __name__ == "__main__":
    main()
