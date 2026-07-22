from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from core.metrics import evaluate_fast_metrics
from diagnostics.continuous_user_rate_feasibility_audit import (
    ForcedUserRBCountScheduler,
)
from diagnostics.fd_hbf_rate_decomposition_diagnostic import (
    EXPECTED_CONFIG_HASH,
    SavedPairingReplayScheduler,
    _build_legacy_snapshot,
    _json_list,
    _legacy_scheduler_configs,
    _read_csv,
    _select_ablation_rows,
    _stay_action,
    _validate_saved_assignments,
)
from diagnostics.qos_aware_hbf_diagnostic import SOURCE
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from solvers.communication_only_baseline import (
    solve_max_min_sinr_communication_only,
)
from solvers.power_accounting import fd_total_power
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash, make_stage1_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_qos_aware_hbf_repair"
    / "communication_only_max_min"
)
LEGACY_ARTIFACT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_rate_decomposition_and_calibration"
    / "ablations"
    / "controlled_ablation_summary.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valid communication-only max-min SINR diagnostic"
    )
    parser.add_argument("--source-csv", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    run_diagnostic(
        args.source_csv,
        args.output_dir,
        config=config,
        duration=int(args.duration),
        warmup_duration=int(args.trajectory_warmup_duration),
    )


def run_diagnostic(
    source_path: Path,
    output_dir: Path,
    *,
    config,
    duration: int,
    warmup_duration: int,
) -> dict[str, Any]:
    selected = _select_ablation_rows(_read_csv(source_path))
    if len(selected) < 6:
        raise AssertionError("valid communication-only baseline requires six fixed cases")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    snapshots: dict[tuple[str, int], tuple[Any, dict[str, Any], str]] = {}
    points: list[dict[str, Any]] = []
    started = time.perf_counter()

    for point_index, source in enumerate(selected):
        key = (source["placement_mode"], int(source["trajectory_offset"]))
        if key not in snapshots:
            snapshots[key] = _build_legacy_snapshot(
                config, scenario, key[0], key[1], warmup_duration
            )
        env, snapshot, current_hash = snapshots[key]
        scheduler_config, qos_config = _legacy_scheduler_configs()
        base = QueueAwareOrthogonalJointScheduler(
            config,
            scheduler_config=scheduler_config,
            qos_config=qos_config,
        )
        env.scheduler = base
        env.restore_full_snapshot(snapshot)
        env.use_hbf = False
        user = int(source["user_index"])
        forced = ForcedUserRBCountScheduler(
            config,
            user,
            int(source["assigned_rb_count"]),
            base_state=env.scheduler.state_dict(),
            scheduler_config=scheduler_config,
            qos_config=qos_config,
        )
        env.scheduler = SavedPairingReplayScheduler(
            forced,
            target_user=user,
            expected_target_rb_by_interval=_json_list(
                source["assigned_rb_indices_by_interval"]
            ),
            sensing_object_by_interval=_json_list(
                source["sensing_pair_assignments_by_interval"]
            ),
        )
        env.step_top(_stay_action(config, duration))
        _validate_saved_assignments(env.last_fast_records, source, config)

        intervals = []
        for interval, record in enumerate(env.last_fast_records):
            channel = record["channel"]
            schedule = record["schedule"]
            joint_fd = record["fd_result"]
            joint_metric = evaluate_fast_metrics(channel, joint_fd, schedule, config)
            no_sensing_fd = _metric_only_no_sensing_fd(joint_fd)
            no_sensing_metric = evaluate_fast_metrics(
                channel, no_sensing_fd, schedule, config
            )
            comm_only = solve_max_min_sinr_communication_only(
                channel, schedule, config
            )
            comm_metric = evaluate_fast_metrics(channel, comm_only, schedule, config)
            intervals.append(
                {
                    "interval": interval,
                    "joint_isac_fd_rate_bps": float(joint_metric.rate_per_user[user]),
                    "R_fd_no_sensing_bps": float(
                        no_sensing_metric.rate_per_user[user]
                    ),
                    "communication_only_max_min_rate_bps": float(
                        comm_metric.rate_per_user[user]
                    ),
                    "communication_only_common_sinr_tau": float(
                        comm_only.objective_value
                    ),
                    "communication_only_total_power_w": float(
                        fd_total_power(comm_only, config)
                    ),
                    "joint_isac_total_power_w": float(fd_total_power(joint_fd, config)),
                    "same_assignment": True,
                    "sensing_covariance_exactly_zero": True,
                }
            )
        point = {
            "snapshot_identity": source["snapshot_identity"],
            "current_snapshot_pickle_hash": current_hash,
            "placement_mode": source["placement_mode"],
            "trajectory_offset": int(source["trajectory_offset"]),
            "user_index": user,
            "assigned_rb_count": int(source["assigned_rb_count"]),
            "joint_isac_fd_rate_bps": _mean(intervals, "joint_isac_fd_rate_bps"),
            "R_fd_no_sensing_bps": _mean(intervals, "R_fd_no_sensing_bps"),
            "communication_only_max_min_rate_bps": _mean(
                intervals, "communication_only_max_min_rate_bps"
            ),
            "interference_removal_metric_delta_bps": _mean(
                intervals, "R_fd_no_sensing_bps"
            )
            - _mean(intervals, "joint_isac_fd_rate_bps"),
            "reoptimized_comm_only_delta_vs_joint_bps": _mean(
                intervals, "communication_only_max_min_rate_bps"
            )
            - _mean(intervals, "joint_isac_fd_rate_bps"),
            "intervals": intervals,
        }
        points.append(point)
        _write_json(
            output_dir / "progress.json",
            {"completed": point_index + 1, "total": len(selected), "latest": point},
        )

    summary = {
        "schema_version": "communication_only_max_min_sinr_v1",
        "physical_config_hash": config_hash(config),
        "point_count": len(points),
        "runtime_seconds": time.perf_counter() - started,
        "primary_baseline": "communication_only_max_min_sinr",
        "mathematical_objective": (
            "maximize tau subject to SINR[k,b] >= tau, same assignment, "
            "sum_b tr(C[b]) <= P_total, and S[b] = 0"
        ),
        "metric_only_reference": "R_fd_no_sensing",
        "mean_joint_isac_fd_rate_bps": _mean(points, "joint_isac_fd_rate_bps"),
        "mean_R_fd_no_sensing_bps": _mean(points, "R_fd_no_sensing_bps"),
        "mean_communication_only_max_min_rate_bps": _mean(
            points, "communication_only_max_min_rate_bps"
        ),
        "same_assignment_all_points": True,
        "same_total_power_constraint": True,
        "legacy_ablation_not_rate_optimal": True,
        "legacy_loss_labels_not_scientifically_valid": True,
        "legacy_artifact_preserved": str(LEGACY_ARTIFACT),
        "points": points,
    }
    _write_json(output_dir / "communication_only_max_min_summary.json", summary)
    _write_csv(output_dir / "communication_only_max_min_points.csv", points)
    _write_json(
        output_dir / "legacy_ablation_assessment.json",
        {
            "artifact": str(LEGACY_ARTIFACT),
            "artifact_modified": False,
            "legacy_ablation_not_rate_optimal": True,
            "loss_labels_not_scientifically_valid": True,
        },
    )
    return summary


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def _metric_only_no_sensing_fd(fd_result):
    metric_only = copy.deepcopy(fd_result)
    if metric_only.S is not None:
        metric_only.S = np.zeros_like(np.asarray(metric_only.S, dtype=complex))
    if metric_only.S_tilde is not None:
        metric_only.S_tilde = [
            np.zeros_like(np.asarray(value, dtype=complex))
            for value in metric_only.S_tilde
        ]
    metric_only.audit = {
        **copy.deepcopy(metric_only.audit or {}),
        "metric_only_no_sensing": True,
        "communication_covariance_reoptimized": False,
    }
    return metric_only


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    scalar_rows = [
        {key: value for key, value in row.items() if key != "intervals"}
        for row in rows
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)


if __name__ == "__main__":
    main()
