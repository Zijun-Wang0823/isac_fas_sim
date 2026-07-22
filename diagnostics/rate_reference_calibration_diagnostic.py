from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from core.feasibility_qos import FeasibilityAwareQoSConfig
from core.rate_reference_calibration import (
    initialize_scheduler_from_audit,
    load_audit_calibration_split,
    validate_safe_reference_on_audit,
)
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from train.continuous_stage1_common import load_continuous_stage1_config
from train.stage1_common import config_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Held-out audit validation for upper and safe rate references"
    )
    parser.add_argument(
        "--audit-results-csv",
        type=Path,
        default=(
            Path("runs")
            / "layer1_continuous_16rf"
            / "20260715_rate_decomposition_and_calibration"
            / "power_consistent_user_rate_feasibility_results.csv"
        ),
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / "20260715_rate_decomposition_and_calibration"
        / "calibration_folds"
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_continuous_stage1_config()
    summaries: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    splits = {}
    for fold in ("A", "B"):
        split = load_audit_calibration_split(args.audit_results_csv, fold=fold)
        splits[fold] = split.metadata()
        qos = FeasibilityAwareQoSConfig(
            calibration_mode="audit_calibrated_prior",
            safe_reference_cold_start_mode=(
                "audit_prior_until_online_calibrated"
            ),
            safe_quantile=0.10,
            safe_min_samples=3,
        )
        scheduler = QueueAwareOrthogonalJointScheduler(config, qos_config=qos)
        initialize_scheduler_from_audit(scheduler, split)
        records, summary = validate_safe_reference_on_audit(scheduler, split)
        summaries[fold] = summary
        for row in records:
            all_records.append({"validation_fold": fold, **row})
    gate_pass = bool(
        all(
            summary["strict_no_user_max_above_2_gate_pass"]
            for summary in summaries.values()
        )
    )
    payload = {
        "diagnostic_only_not_training_data": True,
        "completed_audit_rerun": False,
        "config_hash": config_hash(config),
        "splits": splits,
        "folds": summaries,
        "strict_calibration_gate_D_pass": gate_pass,
        "training_permitted_by_gate_D": gate_pass,
    }
    _atomic_write_json(run_dir / "rate_reference_validation_summary.json", payload)
    _write_csv(run_dir / "rate_reference_validation_records.csv", all_records)
    print(json.dumps(_jsonable(payload), indent=2, sort_keys=True), flush=True)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("rate-reference validation produced no rows")
    fieldnames = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(_jsonable(value), separators=(",", ":"))
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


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
