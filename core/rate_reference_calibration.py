from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable

import numpy as np


AUDIT_SPLIT_SALT = "rate-reference-offset-stratified-fold-v2"
EXPECTED_PLACEMENTS = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
)
POWER_CONSISTENT_PROXY_FIELD = "predicted_rate_proxy_power_consistent_bps"


@dataclass(frozen=True)
class AuditCalibrationSplit:
    source_path: str
    source_sha256: str
    fold_name: str
    calibration_offset: int
    validation_offset: int
    placement_modes: tuple[str, ...]
    calibration_rows: tuple[dict[str, str], ...]
    validation_rows: tuple[dict[str, str], ...]
    calibration_identities: tuple[str, ...]
    validation_identities: tuple[str, ...]
    calibration_identity_hash: str
    validation_identity_hash: str
    split_hash: str

    def metadata(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "split_salt": AUDIT_SPLIT_SALT,
            "fold_name": self.fold_name,
            "calibration_offset": self.calibration_offset,
            "validation_offset": self.validation_offset,
            "placement_modes": list(self.placement_modes),
            "calibration_identities": list(self.calibration_identities),
            "validation_identities": list(self.validation_identities),
            "calibration_identity_hash": self.calibration_identity_hash,
            "validation_identity_hash": self.validation_identity_hash,
            "split_hash": self.split_hash,
            "calibration_row_count": len(self.calibration_rows),
            "validation_row_count": len(self.validation_rows),
        }


def load_audit_calibration_split(
    path: str | Path,
    *,
    fold: str = "A",
) -> AuditCalibrationSplit:
    source = Path(path)
    payload = source.read_bytes()
    rows = tuple(csv.DictReader(payload.decode("utf-8").splitlines()))
    if not rows:
        raise ValueError("audit calibration source is empty")
    required = {
        "snapshot_identity",
        "placement_mode",
        "trajectory_offset",
        "user_index",
        "assigned_rb_count",
        "actual_hbf_rate_bps",
    }
    missing = sorted(required.difference(rows[0]))
    if missing:
        raise ValueError(f"audit calibration source is missing fields: {missing}")
    fold_name = str(fold).strip().upper()
    if fold_name not in {"A", "B"}:
        raise ValueError("fold must be A or B")
    calibration_offset, validation_offset = ((0, 1) if fold_name == "A" else (1, 0))
    calibration_rows = tuple(
        row for row in rows if int(row["trajectory_offset"]) == calibration_offset
    )
    validation_rows = tuple(
        row for row in rows if int(row["trajectory_offset"]) == validation_offset
    )
    if len(calibration_rows) + len(validation_rows) != len(rows):
        raise ValueError("stratified folds require trajectory offsets 0 and 1 only")
    placement_modes = tuple(sorted({row["placement_mode"] for row in rows}))
    if set(placement_modes) != set(EXPECTED_PLACEMENTS):
        raise ValueError(
            "audit source must contain compact_left, compact_center, and "
            "full_aperture_uniform"
        )
    for name, selected in (
        ("calibration", calibration_rows),
        ("validation", validation_rows),
    ):
        present = {row["placement_mode"] for row in selected}
        if present != set(EXPECTED_PLACEMENTS):
            raise ValueError(f"{name} fold does not contain every placement mode")
    calibration_ids = tuple(sorted({row["snapshot_identity"] for row in calibration_rows}))
    validation_ids = tuple(sorted({row["snapshot_identity"] for row in validation_rows}))
    if set(calibration_ids) & set(validation_ids):
        raise AssertionError("audit calibration and validation identities overlap")
    calibration_hash = _identity_hash(calibration_ids)
    validation_hash = _identity_hash(validation_ids)
    split_hash = _sha256_text(
        f"{AUDIT_SPLIT_SALT}:{fold_name}:{calibration_hash}:{validation_hash}"
    )
    return AuditCalibrationSplit(
        source_path=str(source),
        source_sha256=hashlib.sha256(payload).hexdigest(),
        fold_name=fold_name,
        calibration_offset=calibration_offset,
        validation_offset=validation_offset,
        placement_modes=placement_modes,
        calibration_rows=calibration_rows,
        validation_rows=validation_rows,
        calibration_identities=calibration_ids,
        validation_identities=validation_ids,
        calibration_identity_hash=calibration_hash,
        validation_identity_hash=validation_hash,
        split_hash=split_hash,
    )


def raw_ratio_samples_by_cell(
    split: AuditCalibrationSplit,
    *,
    num_users: int,
    max_rb_count: int,
    epsilon_bps: float,
) -> list[list[np.ndarray]]:
    cells: list[list[list[float]]] = [
        [[] for _ in range(max_rb_count)] for _ in range(num_users)
    ]
    for row in split.calibration_rows:
        user = int(row["user_index"])
        count = int(row["assigned_rb_count"])
        if not 0 <= user < num_users or not 1 <= count <= max_rb_count:
            raise ValueError("audit row user or RB count is outside configured bounds")
        predicted_raw = _power_consistent_proxy(row)
        actual = float(row["actual_hbf_rate_bps"])
        if predicted_raw > epsilon_bps and np.isfinite(actual) and actual >= 0.0:
            cells[user][count - 1].append(
                actual / (predicted_raw + float(epsilon_bps))
            )
    return [
        [np.asarray(values, dtype=float) for values in user_cells]
        for user_cells in cells
    ]


def initialize_scheduler_from_audit(scheduler: Any, split: AuditCalibrationSplit) -> None:
    samples = raw_ratio_samples_by_cell(
        split,
        num_users=scheduler.config.num_users,
        max_rb_count=scheduler.scheduler_config.max_rbs_per_user,
        epsilon_bps=scheduler.qos_config.epsilon_bps,
    )
    scheduler.initialize_audit_calibrated_prior(
        samples,
        split_metadata=split.metadata(),
    )


def validate_safe_reference_on_audit(
    scheduler: Any,
    split: AuditCalibrationSplit,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate fixed raw-to-actual safe calibration without mutating state."""

    records: list[dict[str, Any]] = []
    epsilon = scheduler.qos_config.epsilon_bps
    for row in sorted(
        split.validation_rows,
        key=lambda value: (
            value["placement_mode"],
            value["snapshot_identity"],
            int(value["user_index"]),
            int(value["assigned_rb_count"]),
        ),
    ):
        user = int(row["user_index"])
        count = int(row["assigned_rb_count"])
        raw = _power_consistent_proxy(row)
        eta = float(scheduler.eta_mean[user, count - 1])
        g_safe, sample_count, prior_used = scheduler.safe_factor(user, count)
        actual = float(row["actual_hbf_rate_bps"])
        safe = raw * g_safe
        actual_denominator = actual + epsilon
        upper_ratio = raw / actual_denominator
        safe_ratio = safe / actual_denominator
        records.append(
            {
                "fold_name": split.fold_name,
                "snapshot_identity": row["snapshot_identity"],
                "placement_mode": row["placement_mode"],
                "trajectory_offset": int(row["trajectory_offset"]),
                "user_index": user,
                "selected_rb_count": count,
                "is_reference_max": _as_bool(row.get("is_reference_max", "False")),
                "R_ref_actual_bps": actual,
                "R_ref_upper_power_consistent_bps": raw,
                "R_ref_safe_bps": safe,
                "upper_over_actual_ratio": upper_ratio,
                "safe_over_actual_ratio": safe_ratio,
                "safe_over_actual_overestimation": max(safe_ratio - 1.0, 0.0),
                "absolute_error_bps": abs(safe - actual),
                "absolute_percentage_error": abs(safe - actual) / actual_denominator,
                "log_error": abs(np.log((safe + epsilon) / actual_denominator)),
                "eta_mean_used": eta,
                "g_safe_used": g_safe,
                "calibration_sample_count": sample_count,
                "calibration_ready": sample_count >= scheduler.qos_config.safe_min_samples,
                "safe_prior_used": prior_used,
                "reference_power_mode": scheduler.scheduler_config.reference_power_mode,
            }
        )
    return records, _validation_summary(records, scheduler, split)


def _validation_summary(
    records: list[dict[str, Any]], scheduler: Any, split: AuditCalibrationSplit
) -> dict[str, Any]:
    if not records:
        raise ValueError("audit validation split produced no records")
    global_metrics = _error_metrics(records)
    by_user = _group_metrics(records, "user_index")
    by_rb_count = _group_metrics(records, "selected_rb_count")
    by_placement = _group_metrics(records, "placement_mode")
    worst = max(records, key=lambda row: row["safe_over_actual_ratio"])
    user_max = {
        str(user): max(
            row["safe_over_actual_ratio"]
            for row in records
            if row["user_index"] == user
        )
        for user in range(scheduler.config.num_users)
    }
    coverage = {
        f"user_{user}_rb_count_{count}": int(
            scheduler.safe_residual_sample_counts[user, count - 1]
        )
        for user in range(scheduler.config.num_users)
        for count in range(1, scheduler.scheduler_config.max_rbs_per_user + 1)
    }
    gate_pass = bool(max(user_max.values(), default=float("inf")) <= 2.0)
    return {
        "calibration_mode": scheduler.qos_config.calibration_mode,
        "fold_name": split.fold_name,
        "validation_record_count": len(records),
        **global_metrics,
        "per_user": by_user,
        "per_rb_count": by_rb_count,
        "per_placement": by_placement,
        "user_level_max_safe_over_actual_ratio": user_max,
        "worst_user": int(worst["user_index"]),
        "worst_placement": str(worst["placement_mode"]),
        "worst_rb_count": int(worst["selected_rb_count"]),
        "worst_snapshot_identity": str(worst["snapshot_identity"]),
        "maximum_safe_over_actual_ratio": float(worst["safe_over_actual_ratio"]),
        "strict_no_user_max_above_2_gate_pass": gate_pass,
        "calibration_coverage_by_user_rb_count": coverage,
        "audit_split": split.metadata(),
    }


def _error_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    selected = list(rows)
    safe_ratio = np.asarray([row["safe_over_actual_ratio"] for row in selected])
    percentage_error = np.asarray(
        [row["absolute_percentage_error"] for row in selected]
    )
    overestimation = np.maximum(safe_ratio - 1.0, 0.0)
    return {
        "count": len(selected),
        "median_absolute_percentage_error": float(np.median(percentage_error)),
        "p90_overestimation": float(np.quantile(overestimation, 0.90)),
        "maximum_overestimation": float(np.max(overestimation)),
        "fraction_safe_over_actual": float(np.mean(safe_ratio > 1.0)),
        "fraction_within_factor_2": float(
            np.mean((safe_ratio >= 0.5) & (safe_ratio <= 2.0))
        ),
        "fraction_within_factor_1_5": float(
            np.mean((safe_ratio >= 1.0 / 1.5) & (safe_ratio <= 1.5))
        ),
        "median_safe_over_actual_ratio": float(np.median(safe_ratio)),
        "p90_safe_over_actual_ratio": float(np.quantile(safe_ratio, 0.90)),
        "maximum_safe_over_actual_ratio": float(np.max(safe_ratio)),
    }


def _group_metrics(
    records: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    values = sorted({row[key] for row in records}, key=str)
    return {
        str(value): _error_metrics([row for row in records if row[key] == value])
        for value in values
    }


def _power_consistent_proxy(row: dict[str, str]) -> float:
    if POWER_CONSISTENT_PROXY_FIELD not in row or not row[POWER_CONSISTENT_PROXY_FIELD]:
        raise ValueError(
            f"audit row is missing exact {POWER_CONSISTENT_PROXY_FIELD}; "
            "run the proxy replay diagnostic before calibration"
        )
    mode = row.get("reference_power_mode", "equal_share_total_power")
    if mode != "equal_share_total_power":
        raise ValueError("audit calibration requires equal_share_total_power proxy rows")
    value = float(row[POWER_CONSISTENT_PROXY_FIELD])
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("power-consistent audit proxy must be positive and finite")
    return value


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _identity_hash(values: tuple[str, ...]) -> str:
    return _sha256_text("|".join(values))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
