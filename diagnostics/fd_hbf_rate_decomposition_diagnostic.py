from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.continuous_ports import continuous_positions_to_coordinates
from core.feasibility_qos import FeasibilityAwareQoSConfig
from core.rate_reference_calibration import POWER_CONSISTENT_PROXY_FIELD
from core.metrics import evaluate_fast_metrics
from core.types import ContinuousPlacementTopAction, FDResult, ScheduleAction
from diagnostics.continuous_user_rate_feasibility_audit import (
    ForcedUserRBCountScheduler,
    _snapshot_hash,
)
from policies.csi_aware_scheduler import (
    JointSchedulerConfig,
    QueueAwareOrthogonalJointScheduler,
    compute_comm_proxy,
)
from solvers.hbf_hardware import build_available_array_view
from solvers.hbf_communication_preservation import (
    HBFCommunicationPreservationConfig,
)
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp
from solvers.power_accounting import fd_total_power
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    apply_continuous_initial_placement,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash, make_stage1_env, make_stage1_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_feasibility_aware_qos_full_audit"
    / "user_rate_feasibility_results.csv"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_rate_decomposition_and_calibration"
)
EXPECTED_CONFIG_HASH = "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Five-stage FD/HBF rate diagnostic")
    parser.add_argument(
        "--mode",
        choices=("proxy-replay", "tier1", "tier2", "ablations", "all"),
        default="proxy-replay",
    )
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    enriched_path = args.run_dir / "power_consistent_user_rate_feasibility_results.csv"
    if args.mode in {"proxy-replay", "all"}:
        replay_power_consistent_proxies(
            args.audit_csv,
            enriched_path,
            config=config,
            warmup_duration=int(args.trajectory_warmup_duration),
        )
    source = enriched_path if enriched_path.is_file() else args.audit_csv
    if args.mode in {"tier1", "all"}:
        run_physical_tier(
            source,
            args.run_dir / "tier1",
            tier="tier1",
            config=config,
            duration=int(args.duration),
            warmup_duration=int(args.trajectory_warmup_duration),
        )
    if args.mode in {"tier2", "all"}:
        run_physical_tier(
            source,
            args.run_dir / "tier2",
            tier="tier2",
            config=config,
            duration=int(args.duration),
            warmup_duration=int(args.trajectory_warmup_duration),
        )
    if args.mode in {"ablations", "all"}:
        run_controlled_ablations(
            source,
            args.run_dir / "ablations",
            config=config,
            duration=int(args.duration),
            warmup_duration=int(args.trajectory_warmup_duration),
        )


def replay_power_consistent_proxies(
    source_path: Path,
    output_path: Path,
    *,
    config,
    warmup_duration: int,
) -> dict[str, Any]:
    rows = _read_csv(source_path)
    expected_points = 3 * 2 * config.num_users * 4
    if len(rows) != expected_points:
        raise ValueError(f"completed audit must contain {expected_points} rows")
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    per_group_rates: dict[tuple[str, int], list[np.ndarray]] = {}
    per_group_geometry_hash: dict[tuple[str, int], str] = {}
    for placement in sorted({row["placement_mode"] for row in rows}):
        for offset in sorted({int(row["trajectory_offset"]) for row in rows}):
            env = make_stage1_env(
                config,
                scenario,
                hbf_mode="fixed_direction_rank_one_communication_repair",
            )
            apply_continuous_initial_placement(env, placement)
            env._advance_mobility(
                float(offset * warmup_duration)
                * float(config.pilot_time + config.data_time)
            )
            rates = []
            geometry_payload = []
            for _ in range(2):
                env._advance_mobility(config.pilot_time)
                channel = _current_channel(env)
                norm_sq = np.sum(np.abs(channel.h) ** 2, axis=2).T
                rate = float(config.rb_bandwidth) * np.log2(
                    1.0
                    + (float(config.p_max) / config.num_rb)
                    * norm_sq
                    / np.asarray(config.noise_power_comm)[None, :]
                )
                rates.append(rate)
                geometry_payload.extend(
                    [env.user_positions.copy(), env.object_positions.copy()]
                )
                env._advance_mobility(config.data_time)
            key = (placement, offset)
            per_group_rates[key] = rates
            per_group_geometry_hash[key] = _arrays_hash(geometry_payload)

    max_legacy_replay_relative_error = 0.0
    for row in rows:
        key = (row["placement_mode"], int(row["trajectory_offset"]))
        user = int(row["user_index"])
        selected_by_interval = _json_list(row["assigned_rb_indices_by_interval"])
        sensing_by_interval = _json_list(row["sensing_pair_assignments_by_interval"])
        if len(selected_by_interval) != 2 or len(sensing_by_interval) != 2:
            raise ValueError("saved audit assignments must contain two intervals")
        equal_rates = []
        legacy_rates = []
        for interval, selected in enumerate(selected_by_interval):
            indices = np.asarray(selected, dtype=np.int64)
            if indices.size != int(row["assigned_rb_count"]):
                raise AssertionError("saved assigned RB count does not match indices")
            if len(sensing_by_interval[interval]) != config.num_rb:
                raise AssertionError("saved sensing pairing does not cover every RB")
            equal_rates.append(
                float(np.sum(per_group_rates[key][interval][indices, user]))
            )
            equal_per_rb = per_group_rates[key][interval][indices, user]
            equal_snr = np.maximum(
                np.exp2(equal_per_rb / config.rb_bandwidth) - 1.0, 0.0
            )
            legacy_rates.append(
                float(
                    np.sum(
                        config.rb_bandwidth
                        * np.log2(
                            1.0
                            + equal_snr
                            * config.reference_power
                            / (config.p_max / config.num_rb)
                        )
                    )
                )
            )
        legacy_mean = float(np.mean(legacy_rates))
        stored_legacy = float(row["predicted_rate_proxy_bps"])
        relative_error = abs(legacy_mean - stored_legacy) / max(abs(stored_legacy), 1.0)
        max_legacy_replay_relative_error = max(
            max_legacy_replay_relative_error, relative_error
        )
        if relative_error > 1.0e-9:
            raise AssertionError(
                "saved legacy proxy cannot be exactly reconstructed from saved RB indices"
            )
        row[POWER_CONSISTENT_PROXY_FIELD] = float(np.mean(equal_rates))
        row["predicted_rate_proxy_power_consistent_by_interval_bps"] = equal_rates
        row["reference_power_mode"] = "equal_share_total_power"
        row["active_rb_count"] = config.num_rb
        row["total_power_budget"] = float(config.p_max)
        row["P_reference_per_rb"] = float(config.p_max) / config.num_rb
        row["proxy_replay_geometry_hash"] = per_group_geometry_hash[key]
        row["proxy_replay_assignment_source"] = (
            "saved assigned_rb_indices_by_interval; no scheduler reassignment"
        )
    _write_csv(output_path, rows)
    summary = {
        "schema_version": "power_consistent_proxy_replay_v1",
        "source_path": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "output_path": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "row_count": len(rows),
        "reference_power_mode": "equal_share_total_power",
        "active_rb_count": config.num_rb,
        "total_power_budget": float(config.p_max),
        "P_reference_per_rb": float(config.p_max) / config.num_rb,
        "max_legacy_proxy_replay_relative_error": max_legacy_replay_relative_error,
        "physical_config_hash": config_hash(config),
        "fd_hbf_solve_count": 0,
    }
    _write_json(output_path.with_suffix(".summary.json"), summary)
    return summary


def run_physical_tier(
    source_path: Path,
    output_dir: Path,
    *,
    tier: str,
    config,
    duration: int,
    warmup_duration: int,
) -> dict[str, Any]:
    rows = _read_csv(source_path)
    selected = _select_tier1(rows) if tier == "tier1" else _select_tier2(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    snapshots: dict[tuple[str, int], tuple[Any, dict[str, Any], str]] = {}
    results = []
    full_records = []
    started = time.perf_counter()
    for index, row in enumerate(selected):
        key = (row["placement_mode"], int(row["trajectory_offset"]))
        if key not in snapshots:
            snapshots[key] = _build_legacy_snapshot(
                config, scenario, key[0], key[1], warmup_duration
            )
        env, snapshot, reconstructed_identity = snapshots[key]
        expected_identity = str(row["snapshot_identity"])
        legacy_config, legacy_qos = _legacy_scheduler_configs()
        base = QueueAwareOrthogonalJointScheduler(
            config, scheduler_config=legacy_config, qos_config=legacy_qos
        )
        env.scheduler = base
        env.restore_full_snapshot(snapshot)
        base_state = env.scheduler.state_dict()
        forced_scheduler = ForcedUserRBCountScheduler(
            config,
            int(row["user_index"]),
            int(row["assigned_rb_count"]),
            base_state=base_state,
            scheduler_config=legacy_config,
            qos_config=legacy_qos,
        )
        env.scheduler = SavedPairingReplayScheduler(
            forced_scheduler,
            target_user=int(row["user_index"]),
            expected_target_rb_by_interval=_json_list(
                row["assigned_rb_indices_by_interval"]
            ),
            sensing_object_by_interval=_json_list(
                row["sensing_pair_assignments_by_interval"]
            ),
        )
        point_started = time.perf_counter()
        env.step_top(_stay_action(config, duration))
        _validate_saved_assignments(env.last_fast_records, row, config)
        summary, point_records = _decomposition_point(env.last_fast_records, row)
        legacy_relative_error = abs(
            summary["R_user_legacy_proxy_bps"]
            - float(row["predicted_rate_proxy_bps"])
        ) / max(abs(float(row["predicted_rate_proxy_bps"])), 1.0)
        if legacy_relative_error > 1.0e-9:
            raise AssertionError(
                "physical reconstruction does not match the saved legacy proxy"
            )
        summary.update(
            {
                "saved_snapshot_identity": expected_identity,
                "current_snapshot_pickle_hash": reconstructed_identity,
                "snapshot_pickle_hash_match": (
                    reconstructed_identity == expected_identity
                ),
                "snapshot_identity_source": "completed audit CSV",
                "legacy_proxy_reconstruction_relative_error": (
                    legacy_relative_error
                ),
            }
        )
        summary["runtime_seconds"] = time.perf_counter() - point_started
        summary["tier"] = tier
        results.append(summary)
        full_records.append(
            {
                "point": summary,
                "interval_decompositions": point_records,
            }
        )
        _write_json(
            output_dir / "progress.json",
            {"completed": index + 1, "total": len(selected), "latest": summary},
        )
    aggregate = _tier_summary(results, tier, config, time.perf_counter() - started)
    _write_csv(output_dir / "rate_decomposition_points.csv", results)
    _write_json(output_dir / "rate_decomposition_full.json", full_records)
    _write_json(output_dir / "rate_decomposition_summary.json", aggregate)
    return aggregate


class SavedPairingReplayScheduler:
    """Replay saved target-RB and sensing assignments without re-selection."""

    def __init__(
        self,
        base: ForcedUserRBCountScheduler,
        *,
        target_user: int,
        expected_target_rb_by_interval: list[list[int]],
        sensing_object_by_interval: list[list[int]],
    ) -> None:
        self.base = base
        self.config = base.config
        self.target_user = int(target_user)
        self.expected_target_rb_by_interval = expected_target_rb_by_interval
        self.sensing_object_by_interval = sensing_object_by_interval
        self.interval = 0

    @property
    def last_diagnostics(self):
        return self.base.last_diagnostics

    def schedule(self, csi, q_buf, rate_violation, sensing_history):
        if self.interval >= len(self.expected_target_rb_by_interval):
            raise RuntimeError("saved pairing replay exceeded its interval count")
        action = self.base.schedule(csi, q_buf, rate_violation, sensing_history)
        expected_rb = self.expected_target_rb_by_interval[self.interval]
        actual_rb = np.flatnonzero(action.M_c[:, self.target_user]).tolist()
        if actual_rb != expected_rb:
            users = np.argmax(action.M_c, axis=1).astype(np.int64)
            expected_set = set(int(value) for value in expected_rb)
            actual_set = set(actual_rb)
            missing = sorted(expected_set - actual_set)
            extra = sorted(actual_set - expected_set)
            if len(missing) != len(extra):
                raise AssertionError("saved target RB count differs from forced count")
            for missing_rb, extra_rb in zip(missing, extra, strict=True):
                donor = int(users[missing_rb])
                users[missing_rb] = self.target_user
                users[extra_rb] = donor
            M_c = np.zeros_like(action.M_c)
            M_c[np.arange(self.config.num_rb), users] = True
            action = ScheduleAction(M_c=M_c, M_s=action.M_s.copy())
            if np.flatnonzero(action.M_c[:, self.target_user]).tolist() != expected_rb:
                raise AssertionError("minimal target-RB replay swap failed")
        objects = np.asarray(
            self.sensing_object_by_interval[self.interval], dtype=np.int64
        )
        if objects.shape != (self.config.num_rb,) or np.any(
            (objects < 0) | (objects >= self.config.num_objects)
        ):
            raise ValueError("saved sensing pairing is invalid")
        M_s = np.zeros_like(action.M_s)
        M_s[np.arange(self.config.num_rb), objects] = True
        replay = ScheduleAction(M_c=action.M_c.copy(), M_s=M_s)
        replay.validate(self.config)
        diagnostics = self.base.last_diagnostics
        if diagnostics is not None:
            users = np.argmax(replay.M_c, axis=1)
            counts = np.bincount(users, minlength=self.config.num_users)
            raw_rate, _, _ = compute_comm_proxy(
                csi,
                self.config,
                reference_power_mode="legacy_per_rb_full_power",
                active_rb_count=self.config.num_rb,
            )
            assigned_raw = np.zeros(self.config.num_users)
            assigned_calibrated = np.zeros(self.config.num_users)
            for rb, user in enumerate(users):
                assigned_raw[user] += raw_rate[rb, user]
                assigned_calibrated[user] += raw_rate[rb, user] * (
                    self.base.base.eta_mean[user, counts[user] - 1]
                )
            diagnostics.selected_users = users.copy()
            diagnostics.per_user_rb_counts = counts
            diagnostics.assigned_raw_predicted_rate_bps = assigned_raw
            diagnostics.assigned_predicted_rate_bps = assigned_calibrated
            diagnostics.assigned_predicted_service_bits = (
                self.config.data_time * assigned_calibrated
            )
            diagnostics.selected_objects = objects.copy()
            diagnostics.per_object_rb_counts = np.bincount(
                objects, minlength=self.config.num_objects
            )
            diagnostics.selected_rho_cs = np.asarray(csi.rho_cs)[
                np.arange(self.config.num_rb), users, objects
            ]
            assigned_objects = np.full_like(
                diagnostics.assigned_sensing_object_indices, -1
            )
            for user in range(self.config.num_users):
                selected = np.flatnonzero(users == user)
                assigned_objects[user, : selected.size] = objects[selected]
            diagnostics.assigned_sensing_object_indices = assigned_objects
        self.interval += 1
        return replay

    def observe_outcome(self, schedule, **kwargs):
        self.base.observe_outcome(schedule, **kwargs)


def run_controlled_ablations(
    source_path: Path,
    output_dir: Path,
    *,
    config,
    duration: int,
    warmup_duration: int,
) -> dict[str, Any]:
    rows = _select_ablation_rows(_read_csv(source_path))
    if len(rows) > 6:
        raise AssertionError("controlled ablation point cap exceeded")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    snapshots = {}
    results = []
    started = time.perf_counter()
    for point_index, row in enumerate(rows):
        key = (row["placement_mode"], int(row["trajectory_offset"]))
        if key not in snapshots:
            snapshots[key] = _build_legacy_snapshot(
                config, scenario, key[0], key[1], warmup_duration
            )
        env, snapshot, current_hash = snapshots[key]
        legacy_config, legacy_qos = _legacy_scheduler_configs()
        base = QueueAwareOrthogonalJointScheduler(
            config, scheduler_config=legacy_config, qos_config=legacy_qos
        )
        env.scheduler = base
        env.restore_full_snapshot(snapshot)
        forced = ForcedUserRBCountScheduler(
            config,
            int(row["user_index"]),
            int(row["assigned_rb_count"]),
            base_state=env.scheduler.state_dict(),
            scheduler_config=legacy_config,
            qos_config=legacy_qos,
        )
        env.scheduler = SavedPairingReplayScheduler(
            forced,
            target_user=int(row["user_index"]),
            expected_target_rb_by_interval=_json_list(
                row["assigned_rb_indices_by_interval"]
            ),
            sensing_object_by_interval=_json_list(
                row["sensing_pair_assignments_by_interval"]
            ),
        )
        env.step_top(_stay_action(config, duration))
        _validate_saved_assignments(env.last_fast_records, row, config)
        user = int(row["user_index"])
        interval_rows = []
        for interval, record in enumerate(env.last_fast_records):
            decomposition = record["rate_decomposition"]
            schedule = record["schedule"]
            comm_only_schedule = ScheduleAction(
                M_c=schedule.M_c.copy(), M_s=np.zeros_like(schedule.M_s)
            )
            comm_only_fd = _solve_power_matched_comm_only(
                record["channel"], comm_only_schedule, config
            )
            comm_only_metric = evaluate_fast_metrics(
                record["channel"], comm_only_fd, comm_only_schedule, config
            )
            single_mask = np.zeros_like(schedule.M_c)
            selected = np.flatnonzero(schedule.M_c[:, user])
            single_mask[selected, user] = True
            single_schedule = ScheduleAction(
                M_c=single_mask, M_s=np.zeros_like(schedule.M_s)
            )
            single_fd = _solve_power_matched_comm_only(
                record["channel"], single_schedule, config
            )
            single_metric = evaluate_fast_metrics(
                record["channel"], single_fd, single_schedule, config
            )
            interval_rows.append(
                {
                    "interval": interval,
                    "joint_isac_fd_covariance_bps": float(
                        decomposition.user_rates_bps["fd_covariance"][user]
                    ),
                    "multiuser_comm_only_fd_bps": float(
                        comm_only_metric.rate_per_user[user]
                    ),
                    "single_user_comm_only_fd_bps": float(
                        single_metric.rate_per_user[user]
                    ),
                    "joint_isac_compact_fd_bps": float(
                        decomposition.user_rates_bps["compact_fd"][user]
                    ),
                    "joint_isac_hbf_bps": float(
                        decomposition.user_rates_bps["hbf"][user]
                    ),
                    "multiuser_comm_only_power_w": float(
                        comm_only_metric.total_power
                    ),
                    "single_user_comm_only_power_w": float(
                        single_metric.total_power
                    ),
                    "multiuser_comm_only_status": comm_only_fd.status,
                    "single_user_comm_only_status": single_fd.status,
                }
            )
        aggregated = {
            key: float(np.mean([value[key] for value in interval_rows]))
            for key in (
                "joint_isac_fd_covariance_bps",
                "multiuser_comm_only_fd_bps",
                "single_user_comm_only_fd_bps",
                "joint_isac_compact_fd_bps",
                "joint_isac_hbf_bps",
                "multiuser_comm_only_power_w",
                "single_user_comm_only_power_w",
            )
        }
        result = {
            "snapshot_identity": row["snapshot_identity"],
            "current_snapshot_pickle_hash": current_hash,
            "placement_mode": row["placement_mode"],
            "trajectory_offset": int(row["trajectory_offset"]),
            "user_index": user,
            "assigned_rb_count": int(row["assigned_rb_count"]),
            **aggregated,
            "scheduling_competition_loss_bps": (
                aggregated["single_user_comm_only_fd_bps"]
                - aggregated["multiuser_comm_only_fd_bps"]
            ),
            "sensing_coexistence_loss_bps": (
                aggregated["multiuser_comm_only_fd_bps"]
                - aggregated["joint_isac_fd_covariance_bps"]
            ),
            "compact_factor_loss_bps": (
                aggregated["joint_isac_fd_covariance_bps"]
                - aggregated["joint_isac_compact_fd_bps"]
            ),
            "hbf_realization_loss_bps": (
                aggregated["joint_isac_compact_fd_bps"]
                - aggregated["joint_isac_hbf_bps"]
            ),
            "intervals": interval_rows,
            "diagnostic_only_not_deployable_mode": True,
            "legacy_ablation_not_rate_optimal": True,
            "loss_labels_not_scientifically_valid": True,
        }
        results.append(result)
        _write_json(
            output_dir / "progress.json",
            {"completed": point_index + 1, "total": len(rows), "latest": result},
        )
    losses = (
        "scheduling_competition_loss_bps",
        "sensing_coexistence_loss_bps",
        "compact_factor_loss_bps",
        "hbf_realization_loss_bps",
    )
    summary = {
        "schema_version": "controlled_fd_hbf_rate_ablations_v1",
        "point_count": len(results),
        "physical_config_hash": config_hash(config),
        "runtime_seconds": time.perf_counter() - started,
        "mean_loss_bps": {
            name: float(np.mean([row[name] for row in results])) for name in losses
        },
        "points": results,
        "diagnostic_only_not_deployable_mode": True,
        "legacy_ablation_not_rate_optimal": True,
        "loss_labels_not_scientifically_valid": True,
    }
    _write_csv(output_dir / "controlled_ablation_points.csv", results)
    _write_json(output_dir / "controlled_ablation_summary.json", summary)
    return summary


def _solve_power_matched_comm_only(channel, schedule, config) -> FDResult:
    result = solve_fd_reduced_sdp(
        channel,
        schedule,
        config,
        gamma_min=config.scientific_gamma_min,
    )
    power = fd_total_power(result, config)
    if not np.isfinite(power) or power <= config.epsilon:
        raise RuntimeError("communication-only FD solve produced zero power")
    scale = float(config.p_max) / power
    C = None if result.C is None else np.asarray(result.C, dtype=complex) * scale
    S = (
        None
        if result.S is None
        else np.zeros_like(np.asarray(result.S, dtype=complex))
    )
    C_tilde = None
    S_tilde = None
    if result.C_tilde is not None:
        C_tilde = [
            [np.asarray(value, dtype=complex) * scale for value in rb]
            for rb in result.C_tilde
        ]
        S_tilde = [
            np.zeros_like(np.asarray(value, dtype=complex))
            for value in result.S_tilde
        ]
    return FDResult(
        C=C,
        S=S,
        xi=result.xi.copy(),
        objective_value=result.objective_value,
        status=result.status,
        audit={
            **copy.deepcopy(result.audit or {}),
            "diagnostic_comm_only": True,
            "legacy_ablation_not_rate_optimal": True,
            "power_before_match_w": float(power),
            "power_after_match_w": float(config.p_max),
            "power_match_scale": scale,
        },
        reduced_bases=None
        if result.reduced_bases is None
        else [value.copy() for value in result.reduced_bases],
        C_tilde=C_tilde,
        S_tilde=S_tilde,
    )


def _select_ablation_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = []
    for user, count in ((0, 2), (2, 2), (5, 1)):
        candidates = sorted(
            (row for row in rows if int(row["user_index"]) == user),
            key=lambda row: (float(row["actual_hbf_rate_bps"]), _row_key(row)),
        )
        seen = set()
        for row in candidates:
            if row["snapshot_identity"] in seen:
                continue
            selected.append(row)
            seen.add(row["snapshot_identity"])
            if len(seen) == count:
                break
    strong = max(
        (row for row in rows if int(row["user_index"]) in {1, 3, 4}),
        key=lambda row: (float(row["actual_hbf_rate_bps"]), _row_key(row)),
    )
    selected.append(strong)
    return _deduplicate_rows(selected)


def _select_tier1(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    quotas = {0: (2, False), 2: (2, False), 5: (1, False), 1: (1, True), 3: (1, True), 4: (1, True)}
    for user, (count, strongest) in quotas.items():
        candidates = [row for row in rows if int(row["user_index"]) == user]
        candidates.sort(
            key=lambda row: (
                float(row["actual_hbf_rate_bps"]),
                row["placement_mode"],
                int(row["trajectory_offset"]),
                int(row["assigned_rb_count"]),
            ),
            reverse=strongest,
        )
        seen_snapshots = set()
        for row in candidates:
            snapshot = row["snapshot_identity"]
            if snapshot in seen_snapshots:
                continue
            selected.append(row)
            seen_snapshots.add(snapshot)
            if len(seen_snapshots) == count:
                break
    required_placements = {"compact_left", "compact_center", "full_aperture_uniform"}
    required_offsets = {0, 1}
    for placement in sorted(required_placements - {row["placement_mode"] for row in selected}):
        selected.append(
            min(
                (row for row in rows if row["placement_mode"] == placement),
                key=lambda row: (float(row["actual_hbf_rate_bps"]), _row_key(row)),
            )
        )
    for offset in sorted(required_offsets - {int(row["trajectory_offset"]) for row in selected}):
        selected.append(
            min(
                (row for row in rows if int(row["trajectory_offset"]) == offset),
                key=lambda row: (float(row["actual_hbf_rate_bps"]), _row_key(row)),
            )
        )
    return _deduplicate_rows(selected)


def _select_tier2(
    rows: list[dict[str, str]],
    *,
    excluded_case_keys: set[tuple[str, int, int, int]] | None = None,
) -> list[dict[str, str]]:
    selected = [row for row in rows if _as_bool(row.get("is_reference_max", "False"))]
    expected = 3 * 2 * 6
    if len(selected) != expected:
        raise ValueError(f"Tier 2 requires exactly {expected} best-reference rows")
    excluded = set() if excluded_case_keys is None else set(excluded_case_keys)
    if not excluded:
        output = []
        for reference in sorted(selected, key=_row_key):
            row = dict(reference)
            row["tier2_selection_source"] = "held_out_reference_max"
            row["tier2_replacement_reason"] = ""
            output.append(row)
        return output

    held_out: list[dict[str, str]] = []
    for reference in sorted(selected, key=_row_key):
        reference_key = _row_key(reference)
        if reference_key not in excluded:
            row = dict(reference)
            row["tier2_selection_source"] = "held_out_reference_max"
            row["tier2_replacement_reason"] = ""
            held_out.append(row)
            continue

        stratum = (
            reference["placement_mode"],
            int(reference["trajectory_offset"]),
            int(reference["user_index"]),
        )
        reference_count = int(reference["assigned_rb_count"])
        candidates = [
            row
            for row in rows
            if (
                row["placement_mode"],
                int(row["trajectory_offset"]),
                int(row["user_index"]),
            )
            == stratum
            and _row_key(row) not in excluded
        ]
        if not candidates:
            raise ValueError(f"Tier 2 has no held-out replacement for {reference_key}")
        replacement = min(
            candidates,
            key=lambda row: (
                abs(int(row["assigned_rb_count"]) - reference_count),
                int(row["assigned_rb_count"]),
                _row_key(row),
            ),
        )
        row = dict(replacement)
        row["tier2_selection_source"] = (
            "deterministic_nearest_rb_count_nonoverlap_replacement"
        )
        row["tier2_replacement_reason"] = (
            "reference_max_exactly_overlaps_final_tier1"
        )
        row["tier2_replaced_reference_key"] = "|".join(
            str(value) for value in reference_key
        )
        held_out.append(row)

    keys = [_row_key(row) for row in held_out]
    if len(held_out) != expected or len(set(keys)) != expected:
        raise ValueError("Tier 2 held-out replacement did not preserve 36 unique strata")
    if any(key in excluded for key in keys):
        raise ValueError("Tier 2 held-out replacement still overlaps Tier 1")
    return sorted(held_out, key=_row_key)


def _build_legacy_snapshot(config, scenario, placement: str, offset: int, warmup: int):
    scheduler_config, qos_config = _legacy_scheduler_configs()
    scheduler = QueueAwareOrthogonalJointScheduler(
        config, scheduler_config=scheduler_config, qos_config=qos_config
    )
    env = make_stage1_env(
        config,
        scenario,
        hbf_mode="legacy_unweighted",
        scheduler=scheduler,
    )
    apply_continuous_initial_placement(env, placement)
    _seed_old_safe_prior(scheduler)
    for _ in range(offset):
        env.step_top(_stay_action(config, warmup))
    snapshot = env.get_full_snapshot()
    return env, snapshot, _snapshot_hash(snapshot)


def _legacy_scheduler_configs():
    scheduler_config = JointSchedulerConfig(
        reference_power_mode="legacy_per_rb_full_power"
    )
    qos_config = FeasibilityAwareQoSConfig(safe_factor_prior=1.0e-3)
    return scheduler_config, qos_config


def _seed_old_safe_prior(scheduler: QueueAwareOrthogonalJointScheduler) -> None:
    if np.any(scheduler.safe_residual_sample_counts):
        return
    for user in range(scheduler.config.num_users):
        for count_index in range(scheduler.scheduler_config.max_rbs_per_user):
            for _ in range(scheduler.qos_config.safe_min_samples):
                scheduler._append_safe_residual(user, count_index, 1.0e-3)


def _validate_saved_assignments(records, row: dict[str, str], config) -> None:
    expected_rb = _json_list(row["assigned_rb_indices_by_interval"])
    expected_sensing = _json_list(row["sensing_pair_assignments_by_interval"])
    if len(records) != len(expected_rb) or len(records) != len(expected_sensing):
        raise AssertionError("reconstructed interval count differs from saved audit")
    user = int(row["user_index"])
    for interval, record in enumerate(records):
        actual_rb = np.flatnonzero(record["schedule"].M_c[:, user]).tolist()
        actual_sensing = np.argmax(record["schedule"].M_s, axis=1).tolist()
        if actual_rb != expected_rb[interval]:
            raise AssertionError("scheduler reassignment changed saved target RB indices")
        if actual_sensing != expected_sensing[interval]:
            raise AssertionError("scheduler reassignment changed saved sensing pairing")


def _decomposition_point(records, row: dict[str, str]):
    user = int(row["user_index"])
    decompositions = []
    compact_ranks = []
    retained_fractions = []
    fd_slack = []
    fd_margin = []
    desired_retention = []
    sensing_ratio = []
    beam_cosine = []
    stage_values = {name: [] for name in ("legacy_proxy", "equal_share_proxy", "fd_covariance", "compact_fd", "hbf")}
    fd_no_sensing = []
    fd_comm_power = []
    for record in records:
        decomposition = record["rate_decomposition"]
        if decomposition is None:
            raise RuntimeError("physical record is missing rate decomposition")
        decompositions.append(decomposition.to_serializable())
        for name in stage_values:
            stage_values[name].append(float(decomposition.user_rates_bps[name][user]))
        selected = np.flatnonzero(record["schedule"].M_c[:, user])
        fd_no_sensing.append(float(np.nansum(decomposition.fd_rate_no_sensing_bps[selected, user])))
        fd_comm_power.append(float(np.sum(decomposition.fd_comm_power_w[selected, user])))
        compact_ranks.extend(decomposition.retained_factor_rank[selected, user].tolist())
        retained_fractions.extend(decomposition.retained_power_fraction[selected, user].tolist())
        fd_slack.extend(decomposition.fd_slack[selected, user].tolist())
        fd_margin.extend(decomposition.fd_sinr_margin[selected, user].tolist())
        desired_retention.extend(decomposition.desired_gain_retention_vs_compact[selected, user].tolist())
        sensing_ratio.extend(decomposition.sensing_interference_ratio_vs_compact[selected, user].tolist())
        beam_cosine.extend(decomposition.beam_cosine_similarity[selected, user].tolist())
    means = {name: float(np.mean(values)) for name, values in stage_values.items()}
    classification = _classify_root_cause(
        means,
        fd_no_sensing=float(np.mean(fd_no_sensing)),
        fd_comm_power=float(np.mean(fd_comm_power)),
        rb_count=int(row["assigned_rb_count"]),
        p_equal=float(records[0]["rate_decomposition"].equal_share_reference_power_per_rb_w),
        max_slack=float(np.max(fd_slack, initial=0.0)),
        min_margin=float(np.min(fd_margin, initial=np.inf)),
        min_desired_retention=float(np.nanmin(desired_retention)),
        max_sensing_ratio=float(np.nanmax(sensing_ratio)),
    )
    summary = {
        "snapshot_identity": row["snapshot_identity"],
        "placement_mode": row["placement_mode"],
        "trajectory_offset": int(row["trajectory_offset"]),
        "user_index": user,
        "assigned_rb_count": int(row["assigned_rb_count"]),
        **{f"R_user_{name}_bps": value for name, value in means.items()},
        **{f"R_user_{name}_Mbps": value / 1.0e6 for name, value in means.items()},
        "R_user_fd_no_sensing_bps": float(np.mean(fd_no_sensing)),
        "fd_comm_power_w": float(np.mean(fd_comm_power)),
        "maximum_fd_slack": float(np.max(fd_slack, initial=0.0)),
        "minimum_fd_sinr_margin": float(np.min(fd_margin, initial=np.inf)),
        "retained_factor_ranks": compact_ranks,
        "minimum_retained_power_fraction": float(np.min(retained_fractions, initial=1.0)),
        "minimum_desired_gain_retention_vs_compact": float(np.nanmin(desired_retention)),
        "maximum_sensing_interference_ratio_vs_compact": float(np.nanmax(sensing_ratio)),
        "minimum_beam_cosine_similarity": None
        if np.all(np.isnan(beam_cosine))
        else float(np.nanmin(beam_cosine)),
        **classification,
        "saved_assignment_exact_match": True,
    }
    return summary, decompositions


def _classify_root_cause(
    rates: dict[str, float],
    *,
    fd_no_sensing: float,
    fd_comm_power: float,
    rb_count: int,
    p_equal: float,
    max_slack: float,
    min_margin: float,
    min_desired_retention: float,
    max_sensing_ratio: float,
) -> dict[str, Any]:
    compact_hbf_loss = max(rates["compact_fd"] - rates["hbf"], 0.0)
    losses = {
        "A_legacy_proxy_power_budget_optimism": max(
            rates["legacy_proxy"] - rates["equal_share_proxy"], 0.0
        ),
        "B_fd_communication_power_starvation": max(
            rates["equal_share_proxy"]
            * (1.0 - fd_comm_power / max(p_equal * rb_count, 1.0e-12)),
            0.0,
        ),
        "C_fd_beam_direction_loss": max(rates["equal_share_proxy"] - fd_no_sensing, 0.0),
        "D_fd_sensing_interference_loss": max(fd_no_sensing - rates["fd_covariance"], 0.0),
        "E_fd_slack_or_infeasibility": max(rates["equal_share_proxy"] - rates["fd_covariance"], 0.0)
        if max_slack > 1.0e-8 or min_margin < -1.0e-8
        else 0.0,
        "F_compact_covariance_factorization_loss": max(
            rates["fd_covariance"] - rates["compact_fd"], 0.0
        ),
        "G_hbf_desired_gain_collapse": compact_hbf_loss
        * max(1.0 - min_desired_retention, 0.0),
        "H_hbf_sensing_leakage_increase": compact_hbf_loss
        * max(max_sensing_ratio - 1.0, 0.0),
        "I_physical_channel_deep_fading": max(10.0e6 - rates["equal_share_proxy"], 0.0),
    }
    ordered = sorted(losses.items(), key=lambda item: (-item[1], item[0]))
    return {
        "primary_cause": ordered[0][0],
        "secondary_causes": [name for name, value in ordered[1:] if value > 0.0],
        "measured_loss_attribution_bps": losses,
    }


def _tier_summary(rows, tier: str, config, runtime_seconds: float):
    stages = ("legacy_proxy", "equal_share_proxy", "fd_covariance", "compact_fd", "hbf")
    return {
        "schema_version": "five_stage_rate_decomposition_diagnostic_v1",
        "tier": tier,
        "point_count": len(rows),
        "physical_config_hash": config_hash(config),
        "runtime_seconds": runtime_seconds,
        "all_saved_assignments_exact_match": all(
            row["saved_assignment_exact_match"] for row in rows
        ),
        "mean_stage_rate_bps": {
            stage: float(np.mean([row[f"R_user_{stage}_bps"] for row in rows]))
            for stage in stages
        },
        "minimum_stage_rate_bps": {
            stage: float(np.min([row[f"R_user_{stage}_bps"] for row in rows]))
            for stage in stages
        },
        "primary_cause_counts": _counts(row["primary_cause"] for row in rows),
        "points": rows,
    }


def _current_channel(env):
    coordinates = continuous_positions_to_coordinates(
        env.current_positions_meters, env.config
    )
    view = build_available_array_view(
        env.config,
        continuous_positions_meters=env.current_positions_meters,
        coordinates=coordinates,
    )
    return generate_wideband_nearfield_channel(
        coordinates,
        env.user_positions,
        env.object_positions,
        env.config,
        scatterer_positions_comm=env._comm_scatterer_positions(),
        scatterer_positions_sensing=env._sensing_scatterer_positions(),
        scatterer_gains_comm=env._comm_scatterer_gains(),
        scatterer_gains_sensing=env._sensing_scatterer_gains(),
        random_seed=env.channel_seed,
        available_array_view=view,
    )


def _stay_action(config, duration: int):
    return ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=duration,
    )


def _row_key(row):
    return (
        row["placement_mode"],
        int(row["trajectory_offset"]),
        int(row["user_index"]),
        int(row["assigned_rb_count"]),
    )


def _deduplicate_rows(rows):
    output = {}
    for row in rows:
        output[_row_key(row)] = row
    return [output[key] for key in sorted(output)]


def _counts(values):
    result = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({field for row in rows for field in row})
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key, "")) for key in fields})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(_jsonable(value), separators=(",", ":"))
    return value


def _json_list(value: str):
    result = json.loads(value)
    if not isinstance(result, list):
        raise ValueError("expected saved JSON list")
    return result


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


def _arrays_hash(values: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.asarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


if __name__ == "__main__":
    main()
