from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from core.feasibility_qos import FeasibilityAwareQoSConfig, classify_feasibility
from core.types import ContinuousPlacementTopAction, ScheduleAction
from policies.csi_aware_scheduler import (
    JointSchedulerConfig,
    JointSchedulerDiagnostics,
    QueueAwareOrthogonalJointScheduler,
    compute_comm_proxy,
)
from train.continuous_stage1_common import (
    CONTINUOUS_INITIAL_PLACEMENT_MODES,
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    apply_continuous_initial_placement,
    load_continuous_stage1_config,
)
from train.stage1_common import (
    config_hash,
    make_stage1_env,
    make_stage1_scenario,
    rollout_scientific_audit,
)
from train.train_continuous_layer1 import canonical_reward_breakdown


ABSOLUTE_QOS_TARGET_BPS = 10.0e6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Legal actual-HBF per-user rate feasibility audit"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument(
        "--initial-placement-modes",
        default=",".join(CONTINUOUS_INITIAL_PLACEMENT_MODES),
    )
    parser.add_argument("--trajectory-offsets", default="0,1")
    parser.add_argument("--users", default="0,1,2,3,4,5")
    parser.add_argument("--rb-counts", default="1,2,3,4")
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    return parser.parse_args()


class ForcedUserRBCountScheduler:
    """Diagnostic wrapper enforcing one user's legal RB count.

    The wrapped joint scheduler first creates a complete legal assignment. User
    swaps then change only communication labels, preserving sensing coverage and
    object counts. Every accepted swap respects the active correlation threshold.
    """

    def __init__(
        self,
        config,
        target_user: int,
        target_rb_count: int,
        *,
        base_state: dict[str, Any] | None = None,
        scheduler_config: JointSchedulerConfig | None = None,
        qos_config: FeasibilityAwareQoSConfig | None = None,
    ) -> None:
        self.config = config
        self.target_user = int(target_user)
        self.target_rb_count = int(target_rb_count)
        self.base = QueueAwareOrthogonalJointScheduler(
            config,
            scheduler_config=scheduler_config,
            qos_config=qos_config,
        )
        if base_state is not None:
            self.base.load_state_dict(base_state)

    @property
    def scheduler_config_hash(self) -> str:
        return self.base.scheduler_config_hash

    @property
    def last_diagnostics(self) -> JointSchedulerDiagnostics | None:
        return self.base.last_diagnostics

    def reset_history(self) -> None:
        self.base.reset_history()

    def schedule(
        self,
        csi,
        q_buf: Any,
        rate_violation: Any,
        sensing_history: Any,
    ) -> ScheduleAction:
        action = self.base.schedule(csi, q_buf, rate_violation, sensing_history)
        diagnostics = self.base.last_diagnostics
        if diagnostics is None:
            raise RuntimeError("joint scheduler did not produce diagnostics")
        raw_rate, _, _ = compute_comm_proxy(csi, self.config)
        users = np.argmax(action.M_c, axis=1).astype(np.int64)
        objects = np.argmax(action.M_s, axis=1).astype(np.int64)
        threshold = float(diagnostics.active_correlation_threshold)
        users = force_user_rb_count(
            users,
            objects,
            target_user=self.target_user,
            target_rb_count=self.target_rb_count,
            rate_proxy_bps=raw_rate,
            rho_cs=np.asarray(csi.rho_cs, dtype=float),
            active_threshold=threshold,
            max_rbs_per_user=self.base.scheduler_config.max_rbs_per_user,
            tolerance=self.base.scheduler_config.numerical_tolerance,
        )
        final_counts = np.bincount(users, minlength=self.config.num_users)
        calibrated_rate = np.zeros_like(raw_rate)
        for rb, user in enumerate(users):
            calibrated_rate[rb, user] = raw_rate[rb, user] * (
                self.base.hbf_realizability_factor[user, final_counts[user] - 1]
            )
        predicted_service = float(self.config.data_time) * calibrated_rate
        M_c = np.zeros_like(action.M_c)
        M_c[np.arange(self.config.num_rb), users] = True
        forced = ScheduleAction(M_c=M_c, M_s=action.M_s.copy())
        forced.validate(self.config)
        _validate_forced_assignment(
            forced,
            csi,
            threshold,
            self.base.scheduler_config.max_rbs_per_user,
            self.base.scheduler_config.max_rbs_per_object,
            self.base.scheduler_config.numerical_tolerance,
        )
        assigned_rate = np.zeros(self.config.num_users)
        assigned_raw_rate = np.zeros(self.config.num_users)
        assigned_service = np.zeros(self.config.num_users)
        for rb, user in enumerate(users):
            assigned_rate[user] += calibrated_rate[rb, user]
            assigned_raw_rate[user] += raw_rate[rb, user]
            assigned_service[user] += predicted_service[rb, user]
        selected_rho = np.asarray(csi.rho_cs, dtype=float)[
            np.arange(self.config.num_rb), users, objects
        ]
        diagnostics.selected_users = users.copy()
        diagnostics.selected_objects = objects.copy()
        diagnostics.per_user_rb_counts = np.bincount(
            users, minlength=self.config.num_users
        )
        diagnostics.per_object_rb_counts = np.bincount(
            objects, minlength=self.config.num_objects
        )
        diagnostics.assigned_predicted_rate_bps = assigned_rate
        diagnostics.assigned_raw_predicted_rate_bps = assigned_raw_rate
        diagnostics.assigned_predicted_service_bits = assigned_service
        diagnostics.selected_rho_cs = selected_rho
        diagnostics.rho_cs_quantiles = np.quantile(
            selected_rho, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
        )
        return forced

    def observe_outcome(self, schedule: ScheduleAction, **kwargs: Any) -> None:
        self.base.observe_outcome(schedule, **kwargs)


def force_user_rb_count(
    users: np.ndarray,
    objects: np.ndarray,
    *,
    target_user: int,
    target_rb_count: int,
    rate_proxy_bps: np.ndarray,
    rho_cs: np.ndarray,
    active_threshold: float,
    max_rbs_per_user: int,
    tolerance: float,
) -> np.ndarray:
    result = np.asarray(users, dtype=np.int64).copy()
    objects = np.asarray(objects, dtype=np.int64)
    rates = np.asarray(rate_proxy_bps, dtype=float)
    rho = np.asarray(rho_cs, dtype=float)
    num_users = rates.shape[1]
    if target_user < 0 or target_user >= num_users:
        raise ValueError("target_user is out of range")
    if target_rb_count < 1 or target_rb_count > int(max_rbs_per_user):
        raise ValueError("target_rb_count violates the legal user cap")
    counts = np.bincount(result, minlength=num_users).astype(np.int64)

    while counts[target_user] < target_rb_count:
        candidates = []
        for rb, donor in enumerate(result):
            if donor == target_user or counts[donor] <= 1:
                continue
            sensing_object = int(objects[rb])
            correlation = float(rho[rb, target_user, sensing_object])
            if correlation > active_threshold + tolerance:
                continue
            key = (
                float(rates[rb, target_user]),
                -correlation,
                int(counts[donor]),
                -rb,
                -int(donor),
            )
            candidates.append((key, rb, int(donor)))
        if not candidates:
            raise RuntimeError("no legal donor RB can satisfy the requested user count")
        _, rb, donor = max(candidates, key=lambda item: item[0])
        result[rb] = target_user
        counts[donor] -= 1
        counts[target_user] += 1

    while counts[target_user] > target_rb_count:
        candidates = []
        for rb in np.flatnonzero(result == target_user):
            sensing_object = int(objects[rb])
            for receiver in range(num_users):
                if receiver == target_user or counts[receiver] >= max_rbs_per_user:
                    continue
                correlation = float(rho[rb, receiver, sensing_object])
                if correlation > active_threshold + tolerance:
                    continue
                key = (
                    -float(rates[rb, target_user]),
                    float(rates[rb, receiver]),
                    -correlation,
                    -int(counts[receiver]),
                    -rb,
                    -receiver,
                )
                candidates.append((key, int(rb), receiver))
        if not candidates:
            raise RuntimeError("no legal receiver can reduce the requested user count")
        _, rb, receiver = max(candidates, key=lambda item: item[0])
        result[rb] = receiver
        counts[target_user] -= 1
        counts[receiver] += 1

    # Improve the target RB set by swapping user labels. Counts and sensing
    # coverage remain unchanged, and only strictly better target-rate swaps pass.
    while True:
        best = None
        for target_rb in np.flatnonzero(result == target_user):
            target_object = int(objects[target_rb])
            for candidate_rb in np.flatnonzero(result != target_user):
                donor = int(result[candidate_rb])
                candidate_object = int(objects[candidate_rb])
                if (
                    rho[candidate_rb, target_user, candidate_object]
                    > active_threshold + tolerance
                    or rho[target_rb, donor, target_object]
                    > active_threshold + tolerance
                ):
                    continue
                gain = float(
                    rates[candidate_rb, target_user] - rates[target_rb, target_user]
                )
                if gain <= tolerance:
                    continue
                key = (gain, -int(candidate_rb), -int(target_rb), -donor)
                if best is None or key > best[0]:
                    best = (key, int(target_rb), int(candidate_rb), donor)
        if best is None:
            break
        _, target_rb, candidate_rb, donor = best
        result[target_rb] = donor
        result[candidate_rb] = target_user

    if int(np.count_nonzero(result == target_user)) != target_rb_count:
        raise RuntimeError("forced assignment did not reach the requested RB count")
    return result


def classify_reference_rate(
    reference_rate_bps: float,
    arrival_rate_bps: float,
    absolute_target_bps: float = ABSOLUTE_QOS_TARGET_BPS,
) -> str:
    return classify_feasibility(
        reference_rate_bps,
        arrival_rate_bps,
        absolute_target_bps,
    )


def main() -> None:
    args = parse_args()
    if int(args.scenario_seed) != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    modes = _parse_strings(args.initial_placement_modes)
    offsets = _parse_ints(args.trajectory_offsets)
    users = _parse_ints(args.users)
    rb_counts = _parse_ints(args.rb_counts)
    if any(mode not in CONTINUOUS_INITIAL_PLACEMENT_MODES for mode in modes):
        raise ValueError("unknown continuous initial-placement mode")
    if any(user < 0 or user >= config.num_users for user in users):
        raise ValueError("audit user index is out of range")
    if any(count < 1 or count > 4 for count in rb_counts):
        raise ValueError("audit RB counts must lie in [1, 4]")
    if int(args.duration) not in config.top_duration_choices:
        raise ValueError("audit duration must be a configured top duration")

    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_user_rate_feasibility")
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for mode in modes:
        for offset in offsets:
            base_env = _build_matched_env(
                config,
                scenario,
                mode,
                offset,
                int(args.trajectory_warmup_duration),
            )
            snapshot = base_env.get_full_snapshot()
            snapshot_identity = _snapshot_hash(snapshot)
            for user in users:
                for rb_count in rb_counts:
                    base_env.scheduler = QueueAwareOrthogonalJointScheduler(config)
                    base_env.restore_full_snapshot(snapshot)
                    restored_scheduler_state = base_env.scheduler.state_dict()
                    base_env.scheduler = ForcedUserRBCountScheduler(
                        config,
                        user,
                        rb_count,
                        base_state=restored_scheduler_state,
                    )
                    action = _stay_action(config, int(args.duration))
                    point_started = time.perf_counter()
                    result = base_env.step_top(action)
                    rows.append(
                        _result_row(
                            base_env,
                            result,
                            snapshot_identity=snapshot_identity,
                            placement_mode=mode,
                            trajectory_offset=offset,
                            user=user,
                            requested_rb_count=rb_count,
                            runtime_seconds=time.perf_counter() - point_started,
                        )
                    )
                    _atomic_write_json(
                        run_dir / "user_rate_feasibility_progress.json",
                        {
                            "completed_points": len(rows),
                            "latest": rows[-1],
                            "diagnostic_only_not_training_data": True,
                        },
                    )

    references = _attach_reference_rates(rows, config)
    summary = _summary(
        rows,
        references,
        config,
        modes=modes,
        offsets=offsets,
        users=users,
        rb_counts=rb_counts,
        runtime_seconds=time.perf_counter() - started,
    )
    _write_csv(run_dir / "user_rate_feasibility_results.csv", rows)
    _atomic_write_json(run_dir / "user_rate_feasibility_summary.json", summary)
    _atomic_write_text(
        run_dir / "user_rate_feasibility_report.txt", _report(summary)
    )
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


def _build_matched_env(config, scenario, mode: str, offset: int, warmup: int):
    env = make_stage1_env(
        config,
        scenario,
        hbf_mode="fixed_direction_rank_one_communication_repair",
        scheduler=QueueAwareOrthogonalJointScheduler(config),
    )
    apply_continuous_initial_placement(env, mode)
    for _ in range(int(offset)):
        env.step_top(_stay_action(config, warmup))
    return env


def _stay_action(config, duration: int) -> ContinuousPlacementTopAction:
    return ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=int(duration),
    )


def _result_row(
    env,
    result,
    *,
    snapshot_identity: str,
    placement_mode: str,
    trajectory_offset: int,
    user: int,
    requested_rb_count: int,
    runtime_seconds: float,
) -> dict[str, Any]:
    records = list(env.last_fast_records)
    if not records:
        raise RuntimeError("audit point produced no fast-interval records")
    schedules = [record["schedule"] for record in records]
    actual_rates = np.stack(
        [record["fast_metric"].rate_per_user for record in records]
    )
    assigned_rb_indices = [
        np.flatnonzero(schedule.M_c[:, user]).astype(int).tolist()
        for schedule in schedules
    ]
    assigned_counts = [len(indices) for indices in assigned_rb_indices]
    if any(count != requested_rb_count for count in assigned_counts):
        raise RuntimeError("audit scheduler did not preserve the requested RB count")
    sensing_pairs = [
        np.argmax(schedule.M_s, axis=1).astype(int).tolist() for schedule in schedules
    ]
    predicted_rates = []
    calibrated_predicted_rates = []
    selected_rho = []
    for record, schedule in zip(records, schedules, strict=True):
        proxy, _, _ = compute_comm_proxy(record["csi"], env.config)
        calibration = np.asarray(
            record["scheduler_diagnostics"][
                "hbf_realizability_factor_before"
            ],
            dtype=float,
        )
        calibrated_proxy = proxy * calibration[None, :]
        selected = np.flatnonzero(schedule.M_c[:, user])
        predicted_rates.append(float(np.sum(proxy[selected, user])))
        calibrated_predicted_rates.append(
            float(np.sum(calibrated_proxy[selected, user]))
        )
        users = np.argmax(schedule.M_c, axis=1)
        objects = np.argmax(schedule.M_s, axis=1)
        selected_rho.extend(
            np.asarray(record["csi"].rho_cs)[
                np.arange(env.config.num_rb), users, objects
            ].tolist()
        )
    audit = rollout_scientific_audit(env)
    reward = canonical_reward_breakdown(env, result)
    power_errors = [
        float(record["realized_gap"].hbf_power_match_error) for record in records
    ]
    return {
        "user_index": int(user),
        "snapshot_identity": snapshot_identity,
        "placement_mode": placement_mode,
        "trajectory_offset": int(trajectory_offset),
        "assigned_rb_count": int(requested_rb_count),
        "assigned_rb_indices_by_interval": assigned_rb_indices,
        "sensing_pair_assignments_by_interval": sensing_pairs,
        "predicted_rate_proxy_bps": float(np.mean(predicted_rates)),
        "calibrated_predicted_rate_proxy_bps": float(
            np.mean(calibrated_predicted_rates)
        ),
        "actual_hbf_rate_bps": float(np.mean(actual_rates[:, user])),
        "actual_hbf_rate_by_interval_bps": actual_rates[:, user].tolist(),
        "fd_status": [str(record["fd_result"].status) for record in records],
        "hbf_status": [
            str(record["realized_gap"].hbf_result.status) for record in records
        ],
        "hbf_power_match_error": float(max(power_errors, default=0.0)),
        "assigned_rho_cs_mean": float(np.mean(selected_rho)),
        "assigned_rho_cs_max": float(np.max(selected_rho)),
        "scientifically_valid": bool(audit["scientifically_valid"]),
        "queue_conservation": bool(audit["queue_conservation_pass"]),
        "reward_reconciliation_error": float(reward["reward_reconciliation_error"]),
        "runtime_seconds": float(runtime_seconds),
        "diagnostic_only_not_training_data": True,
    }


def _attach_reference_rates(rows: list[dict[str, Any]], config) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["placement_mode"]),
            int(row["trajectory_offset"]),
            str(row["snapshot_identity"]),
            int(row["user_index"]),
        )
        groups.setdefault(key, []).append(row)
    references = []
    arrivals = np.asarray(config.traffic_arrival_lambda) * float(config.packet_size_bits)
    for key, values in groups.items():
        best = max(
            values,
            key=lambda row: (
                float(row["actual_hbf_rate_bps"]),
                -int(row["assigned_rb_count"]),
            ),
        )
        user = key[-1]
        reference = float(best["actual_hbf_rate_bps"])
        classification = classify_reference_rate(reference, arrivals[user])
        record = {
            "placement_mode": key[0],
            "trajectory_offset": key[1],
            "snapshot_identity": key[2],
            "user_index": user,
            "R_ref_actual_bps": reference,
            "best_assigned_rb_count": int(best["assigned_rb_count"]),
            "best_assigned_rb_indices_by_interval": best[
                "assigned_rb_indices_by_interval"
            ],
            "arrival_rate_bps": float(arrivals[user]),
            "actual_diagnostic_feasibility_class": classification,
        }
        references.append(record)
        for row in values:
            row.update(
                {
                    "R_ref_actual_bps": reference,
                    "arrival_rate_bps": float(arrivals[user]),
                    "actual_diagnostic_feasibility_class": classification,
                    "is_reference_max": row is best,
                }
            )
    return references


def _summary(
    rows: list[dict[str, Any]],
    references: list[dict[str, Any]],
    config,
    *,
    modes: tuple[str, ...],
    offsets: tuple[int, ...],
    users: tuple[int, ...],
    rb_counts: tuple[int, ...],
    runtime_seconds: float,
) -> dict[str, Any]:
    qos_config = FeasibilityAwareQoSConfig()
    by_user = {}
    for user in users:
        values = [row for row in references if row["user_index"] == user]
        rates = np.asarray([row["R_ref_actual_bps"] for row in values], dtype=float)
        classes: dict[str, int] = {}
        for row in values:
            label = str(row["actual_diagnostic_feasibility_class"])
            classes[label] = classes.get(label, 0) + 1
        by_user[str(user)] = {
            "R_ref_actual_by_snapshot_bps": rates.tolist(),
            "R_ref_actual_min_bps": float(np.min(rates)),
            "R_ref_actual_mean_bps": float(np.mean(rates)),
            "R_ref_actual_max_bps": float(np.max(rates)),
            "arrival_rate_bps": float(values[0]["arrival_rate_bps"]),
            "feasibility_class_counts": classes,
            "all_snapshots_traffic_infeasible": bool(
                classes.get("traffic_infeasible", 0) == len(values)
            ),
        }
    return {
        "scenario_seed": SCENARIO9_SEED,
        "config_hash": config_hash(config),
        "qos_config": qos_config.to_dict(),
        "qos_config_hash": qos_config.checksum(),
        "absolute_qos_target_bps": ABSOLUTE_QOS_TARGET_BPS,
        "initial_placement_modes": list(modes),
        "trajectory_offsets": list(offsets),
        "users": list(users),
        "rb_counts": list(rb_counts),
        "duration_fast_intervals": int(rows[0]["fd_status"].__len__()) if rows else 0,
        "point_count": len(rows),
        "snapshot_user_reference_count": len(references),
        "runtime_seconds": float(runtime_seconds),
        "R_ref_actual_definition": (
            "max actual-HBF aggregate user rate over legal audited allocations "
            "with assigned_rb_count <= 4"
        ),
        "all_points_scientifically_valid": bool(
            rows and all(row["scientifically_valid"] for row in rows)
        ),
        "all_points_queue_conserved": bool(
            rows and all(row["queue_conservation"] for row in rows)
        ),
        "max_reward_reconciliation_error": float(
            max((abs(row["reward_reconciliation_error"]) for row in rows), default=0.0)
        ),
        "per_user": by_user,
        "references": references,
        "diagnostic_only_not_training_data": True,
        "bounded_audit_is_not_a_generalization_claim": True,
    }


def _validate_forced_assignment(
    action: ScheduleAction,
    csi,
    active_threshold: float,
    max_user: int,
    max_object: int,
    tolerance: float,
) -> None:
    user_counts = np.sum(action.M_c, axis=0)
    object_counts = np.sum(action.M_s, axis=0)
    if np.any(user_counts < 1) or np.any(user_counts > max_user):
        raise RuntimeError("forced audit assignment violates user coverage/caps")
    if np.any(object_counts < 1) or np.any(object_counts > max_object):
        raise RuntimeError("forced audit assignment violates sensing coverage/caps")
    users = np.argmax(action.M_c, axis=1)
    objects = np.argmax(action.M_s, axis=1)
    rho = np.asarray(csi.rho_cs)[np.arange(action.M_c.shape[0]), users, objects]
    if np.any(rho > active_threshold + tolerance):
        raise RuntimeError("forced audit assignment violates correlation threshold")


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    value = dict(snapshot)
    value.pop("scheduler_state", None)
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _parse_strings(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in str(value).split(",") if item.strip())
    if not result:
        raise ValueError("expected at least one comma-separated value")
    return result


def _parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in _parse_strings(value))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(_jsonable(value), separators=(",", ":"))
                    if isinstance(value, (list, tuple, dict, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _report(summary: dict[str, Any]) -> str:
    lines = [
        "Continuous actual-HBF user-rate feasibility audit",
        "",
        f"Scenario seed: {summary['scenario_seed']}",
        f"Config hash: {summary['config_hash']}",
        f"Audit points: {summary['point_count']}",
        f"Runtime seconds: {summary['runtime_seconds']}",
        f"Scientific validity: {summary['all_points_scientifically_valid']}",
        f"Queue conservation: {summary['all_points_queue_conserved']}",
        "",
    ]
    for user, values in summary["per_user"].items():
        lines.append(
            f"user {user}: R_ref_actual mean={values['R_ref_actual_mean_bps']} "
            f"min={values['R_ref_actual_min_bps']} max={values['R_ref_actual_max_bps']} "
            f"classes={values['feasibility_class_counts']}"
        )
    lines.extend(
        [
            "",
            "Classification is resource-rate evidence from this bounded diagnostic,",
            "not a one-interval claim of queue stability or generalization.",
        ]
    )
    return "\n".join(lines) + "\n"


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(_jsonable(value), indent=2, sort_keys=True))


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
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
