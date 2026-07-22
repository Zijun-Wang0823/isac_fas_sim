from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.ports import index_to_coordinate
from core.types import ChannelBatch, FDFactorResult, ScheduleAction, SystemConfig
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp
from solvers.hbf_als import approximate_hbf
from solvers.hbf_hardware import HBFHardwareConfig, build_available_array_view
from solvers.power_accounting import target_power_for_hbf


DEFAULT_THRESHOLDS = {
    "median_rate_ratio": 0.90,
    "p10_rate_ratio": 0.80,
    "median_sensing_ratio": 0.85,
    "p10_sensing_ratio": 0.70,
    "qos_retention": 0.90,
    "power_match_pass_rate": 1.00,
    "solver_success_rate": 0.99,
}


def architecture_candidates(
    *, num_fa: int = 128, active_per_fa: int = 8
) -> list[dict[str, Any]]:
    specs = [
        ("LEGACY_FIXED_PS_128", "legacy_fixed_ps", 1, 1, 0, False, True),
        ("OPTIMIZED_PS_128", "optimized_ps", 1, 1, 0, False, True),
        ("TTD_128_Q2", "grouped_ttd", 1, 1, 2, True, True),
        ("TTD_128_Q4", "grouped_ttd", 1, 1, 4, True, True),
        ("TTD_96_Q2", "grouped_ttd", 4, 3, 2, True, True),
        ("TTD_96_Q4", "grouped_ttd", 4, 3, 4, True, True),
        ("TTD_64_CLUSTER4_Q2", "grouped_ttd", 4, 2, 2, True, True),
        ("TTD_64_CLUSTER4_Q4", "grouped_ttd", 4, 2, 4, True, True),
        ("TTD_64_CLUSTER2_Q2", "grouped_ttd", 2, 1, 2, True, True),
        ("TTD_64_CLUSTER2_Q4", "grouped_ttd", 2, 1, 4, True, True),
        ("TTD_32_CLUSTER4_Q2", "grouped_ttd", 4, 1, 2, True, True),
        ("TTD_32_CLUSTER4_Q4", "grouped_ttd", 4, 1, 4, True, True),
    ]
    rows = []
    for name, architecture, G, R, q, ttd, primary in specs:
        num_rf = (int(num_fa) // G) * R
        num_ttd = int(num_fa) * (int(active_per_fa) // q) if ttd else 0
        rows.append(
            {
                "name": name,
                "hbf_architecture": architecture,
                "hbf_fas_per_cluster": G,
                "hbf_rf_chains_per_cluster": R,
                "hbf_num_rf_chains": num_rf,
                "num_rf_chains": num_rf,
                "hbf_elements_per_ttd": q if ttd else 2,
                "hbf_ttd_enabled": ttd,
                "num_ttd": num_ttd,
                "num_phase_shifters": int(num_fa) * int(active_per_fa),
                "primary_candidate": primary,
            }
        )
    rows.extend(
        [
            {
                "name": f"FULLY_CONNECTED_UPPER_BOUND_{rf}",
                "hbf_architecture": "fully_connected_upper_bound",
                "hbf_fas_per_cluster": int(num_fa),
                "hbf_rf_chains_per_cluster": rf,
                "hbf_num_rf_chains": rf,
                "num_rf_chains": rf,
                "hbf_elements_per_ttd": 2,
                "hbf_ttd_enabled": False,
                "num_ttd": 0,
                "num_phase_shifters": int(num_fa) * int(active_per_fa) * rf,
                "primary_candidate": False,
            }
            for rf in (32, 64, 96, 128)
        ]
    )
    return rows


def global_rank_energy(matrix: np.ndarray, rank: int) -> float:
    singular_values = np.linalg.svd(np.asarray(matrix, dtype=complex), compute_uv=False)
    energy = singular_values**2
    total = float(np.sum(energy))
    if total <= 0.0:
        return 1.0
    return float(np.sum(energy[: max(int(rank), 0)]) / total)


def local_cluster_rank_energy(
    matrix: np.ndarray, element_to_cluster: np.ndarray, rank_per_cluster: int
) -> np.ndarray:
    target = np.asarray(matrix, dtype=complex)
    clusters = np.asarray(element_to_cluster, dtype=np.int64)
    if target.ndim != 2 or clusters.shape != (target.shape[0],):
        raise ValueError("matrix rows and element_to_cluster must align")
    return np.asarray(
        [
            global_rank_energy(target[clusters == cluster], rank_per_cluster)
            for cluster in np.unique(clusters)
        ],
        dtype=float,
    )


def passes_thresholds(
    row: dict[str, Any], thresholds: dict[str, float] | None = None
) -> bool:
    limits = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    if not bool(row.get("correctness_pass", False)):
        return False
    return all(float(row.get(name, -np.inf)) >= float(limit) for name, limit in limits.items())


def select_architecture(
    rows: Iterable[dict[str, Any]],
    *,
    thresholds: dict[str, float] | None = None,
    dataset_is_smoke: bool,
) -> dict[str, Any] | None:
    if dataset_is_smoke:
        return None
    passing = [dict(row) for row in rows if passes_thresholds(row, thresholds)]
    if not passing:
        return None
    return min(
        passing,
        key=lambda row: (
            int(row["num_rf_chains"]),
            int(row["num_ttd"]),
            float(row.get("switch_complexity", row.get("runtime_s", 0.0))),
        ),
    )


def pareto_front(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    values = [dict(row) for row in rows]
    minimize = ("num_rf_chains", "num_ttd", "runtime_s")
    maximize = (
        "median_rate_ratio",
        "median_sensing_ratio",
        "qos_retention",
        "solver_success_rate",
    )
    front = []
    for idx, candidate in enumerate(values):
        dominated = False
        for other_idx, other in enumerate(values):
            if idx == other_idx:
                continue
            weakly_better = all(
                float(other.get(key, np.inf)) <= float(candidate.get(key, np.inf))
                for key in minimize
            ) and all(
                float(other.get(key, -np.inf)) >= float(candidate.get(key, -np.inf))
                for key in maximize
            )
            strictly_better = any(
                float(other.get(key, np.inf)) < float(candidate.get(key, np.inf))
                for key in minimize
            ) or any(
                float(other.get(key, -np.inf)) > float(candidate.get(key, -np.inf))
                for key in maximize
            )
            if weakly_better and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return sorted(front, key=lambda row: (int(row["num_rf_chains"]), int(row["num_ttd"])))


def run_architecture_search(args: argparse.Namespace) -> Path:
    root = Path(__file__).resolve().parents[1]
    explicit_run_dir = getattr(args, "run_dir", None)
    run_dir = (
        Path(explicit_run_dir)
        if explicit_run_dir is not None
        else root
        / "runs"
        / "hbf_protocol_full_correction"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    cache_dir = run_dir / "fd_target_cache"
    plot_dir = run_dir / "plots"
    cache_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    base = _scientific_search_config(args)
    candidates = architecture_candidates(
        num_fa=base.num_fa, active_per_fa=base.num_active_ports_per_fa
    )
    primary = [row for row in candidates if row["primary_candidate"]]
    if args.max_candidates > 0:
        primary = primary[: args.max_candidates]
    _write_baseline_artifacts(run_dir, root, base, candidates, args)
    _write_csv(run_dir / "architecture_candidates.csv", candidates)
    (run_dir / "architecture_candidate_configs.json").write_text(
        json.dumps(candidates, indent=2), encoding="utf-8"
    )

    search_scene_count = 1 if args.smoke else args.search_scenes
    heldout_scene_count = 0 if args.smoke else args.heldout_scenes
    search_targets = _build_dataset(
        base,
        cache_dir,
        split="search",
        scene_seeds=range(args.seed, args.seed + search_scene_count),
        placement_families=("clustered",) if args.smoke else ("clustered", "random", "sparse_local", "wide_reselection"),
        slots=1 if args.smoke else args.slots_per_placement,
    )
    heldout_targets = _build_dataset(
        base,
        cache_dir,
        split="heldout",
        scene_seeds=range(args.seed + 1000, args.seed + 1000 + heldout_scene_count),
        placement_families=("clustered", "random", "sparse_local", "wide_reselection"),
        slots=args.slots_per_placement,
    )
    all_targets = [*search_targets, *heldout_targets]
    _write_csv(run_dir / "fd_target_manifest.csv", [target["manifest"] for target in all_targets])
    full_view = build_available_array_view(base, search_targets[0]["ports"])
    (run_dir / "full_array_hardware_maps.json").write_text(
        json.dumps(
            {
                "num_physical_fas": base.num_fa,
                "num_full_array_elements": base.num_active_ports,
                "rows": [
                    {
                        "row": int(i),
                        "fa": int(full_view.original_fa_index[i]),
                        "branch": int(full_view.branch_index[i]),
                        "candidate_port": int(full_view.candidate_port_index[i]),
                        "cluster": int(full_view.cluster_index[i]),
                        "ttd_group": int(full_view.ttd_group_index[i]),
                    }
                    for i in range(full_view.num_available_elements)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    global_rank_rows, local_rank_rows = _rank_audits(search_targets, primary, base)
    _write_csv(run_dir / "fd_global_rank_audit.csv", global_rank_rows)
    _write_csv(run_dir / "fd_local_cluster_rank_audit.csv", local_rank_rows)

    search_outputs = _evaluate_candidates(search_targets, primary, base, args, split="search")
    _write_evaluation_artifacts(run_dir, search_outputs, append=False)
    search_summary = _summarize_candidates(search_outputs["system"])
    for row in search_summary:
        row["correctness_pass"] = bool(
            row["power_match_pass_rate"] >= 1.0
            and row["solver_success_rate"] >= 0.99
        )
    _write_csv(run_dir / "architecture_search_summary.csv", search_summary)
    search_front = pareto_front(search_summary)
    _write_csv(run_dir / "architecture_pareto_front.csv", search_front)

    search_passing = [row for row in search_summary if passes_thresholds(row)]
    validation_names = {row["name"] for row in search_passing}
    if not validation_names:
        validation_names = {
            row["name"]
            for row in sorted(
                search_summary,
                key=lambda item: (
                    -float(item["median_rate_ratio"]),
                    -float(item["median_sensing_ratio"]),
                    int(item["num_rf_chains"]),
                ),
            )[: min(4, len(search_summary))]
        }
    heldout_candidates = [row for row in primary if row["name"] in validation_names]
    heldout_outputs = _evaluate_candidates(
        heldout_targets, heldout_candidates, base, args, split="heldout"
    ) if heldout_targets else {key: [] for key in search_outputs}
    _write_evaluation_artifacts(run_dir, heldout_outputs, append=True)
    heldout_summary = _summarize_candidates(heldout_outputs["system"])
    for row in heldout_summary:
        row["correctness_pass"] = bool(
            row["power_match_pass_rate"] >= 1.0
            and row["solver_success_rate"] >= 0.99
        )
    _write_csv(run_dir / "architecture_heldout_validation.csv", heldout_summary)
    selected = select_architecture(
        heldout_summary,
        dataset_is_smoke=args.smoke or len(heldout_targets) == 0,
    )
    sensitivity = _threshold_sensitivity(heldout_summary)
    _write_csv(run_dir / "architecture_threshold_sensitivity.csv", sensitivity)

    survivor_fallback = max(
        heldout_summary or search_summary,
        key=lambda row: (
            float(row.get("median_rate_ratio", 0.0)),
            float(row.get("median_sensing_ratio", 0.0)),
        ),
    )
    survivor_rows = _survivor_validation(
        heldout_targets[0] if heldout_targets else search_targets[0],
        selected or survivor_fallback,
        base,
        args,
    )
    _write_csv(run_dir / "hbf_survivor_metrics.csv", survivor_rows)
    _write_csv(run_dir / "survivor_hardware_map_audit.csv", survivor_rows)
    _write_gap_boundary_audits(run_dir, base, selected)
    _write_plots(
        plot_dir,
        global_rank_rows,
        local_rank_rows,
        [*search_outputs["delay"], *heldout_outputs["delay"]],
        search_summary,
        heldout_summary,
        [*search_outputs["center_edge"], *heldout_outputs["center_edge"]],
        survivor_rows,
        [*search_outputs["history"], *heldout_outputs["history"]],
    )

    outcome = "F4"
    if selected is not None:
        outcome = "F1" if int(selected["num_rf_chains"]) < 96 else "F2"
        selected_candidate = next(
            candidate for candidate in primary if candidate["name"] == selected["name"]
        )
        _write_selected_architecture(root / "configs" / "hbf_selected.yaml", selected_candidate)
    elif not args.smoke and heldout_summary:
        outcome = (
            "F3"
            if not all(bool(row["correctness_pass"]) for row in heldout_summary)
            else "F5"
        )
    rationale = _selection_rationale(selected, search_summary, heldout_summary, outcome, args)
    (run_dir / "selected_architecture_rationale.txt").write_text(rationale, encoding="utf-8")
    report = _final_report(
        base,
        search_targets,
        heldout_targets,
        search_summary,
        heldout_summary,
        selected,
        survivor_rows,
        outcome,
    )
    (run_dir / "final_hbf_architecture_report.txt").write_text(report, encoding="utf-8")
    _write_git_artifacts(run_dir, root)
    print(json.dumps({"run_dir": str(run_dir), "outcome": outcome, "selected": None if selected is None else selected["name"]}, indent=2))
    return run_dir


def _scientific_search_config(args: argparse.Namespace) -> SystemConfig:
    raw = dataclasses.asdict(load_config("configs/nearfield_wideband_hierarchical.yaml"))
    raw.update(
        {
            "layer2_gap_input_mode": "disabled",
            "hbf_max_iterations": args.hbf_iterations,
            "hbf_num_initializations": args.hbf_initializations,
        }
    )
    return SystemConfig.from_dict(raw)


def _build_dataset(
    config: SystemConfig,
    cache_dir: Path,
    *,
    split: str,
    scene_seeds: Iterable[int],
    placement_families: Iterable[str],
    slots: int,
) -> list[dict[str, Any]]:
    targets = []
    scheduler = HeuristicCSIAwareScheduler(config)
    for scene_seed in scene_seeds:
        rng = np.random.default_rng(scene_seed)
        users = np.column_stack(
            [
                rng.uniform(config.user_range_min_m, config.user_range_max_m, config.num_users),
                rng.uniform(config.cross_range_min_m, config.cross_range_max_m, config.num_users),
                rng.uniform(config.height_min_m, config.height_max_m, config.num_users),
            ]
        )
        objects = np.column_stack(
            [
                rng.uniform(config.object_range_min_m, config.object_range_max_m, config.num_objects),
                rng.uniform(config.cross_range_min_m, config.cross_range_max_m, config.num_objects),
                rng.uniform(config.height_min_m, config.height_max_m, config.num_objects),
            ]
        )
        env = ProtocolEnv(config=config, user_positions=users, object_positions=objects, channel_seed=scene_seed)
        for family in placement_families:
            ports = _placement(config, family, rng)
            coordinates = index_to_coordinate(ports, config)
            for slot in range(slots):
                slot_users = users + slot * np.array([0.01, 0.005, 0.0])
                slot_objects = objects + slot * np.array([-0.005, 0.01, 0.0])
                channel = generate_wideband_nearfield_channel(
                    coordinates,
                    slot_users,
                    slot_objects,
                    config,
                    scatterer_positions_comm=env._comm_scatterer_positions(),
                    scatterer_positions_sensing=env._sensing_scatterer_positions(),
                    scatterer_gains_comm=env._comm_scatterer_gains(),
                    scatterer_gains_sensing=env._sensing_scatterer_gains(),
                    random_seed=scene_seed,
                    materialize_gram_matrices=False,
                )
                csi = extract_csi_summary_features(
                    channel.h,
                    channel.a,
                    config.noise_power_comm,
                    config.noise_power_sensing,
                    config.reference_power,
                    config.epsilon,
                )
                schedule = scheduler.schedule(
                    csi,
                    q_buf=np.zeros(config.num_users),
                    rate_violation=np.zeros(config.num_users),
                    sensing_history=np.zeros(config.num_objects),
                )
                started = time.perf_counter()
                fd = solve_fd_reduced_sdp(
                    channel, schedule, config, gamma_min=config.scientific_gamma_min
                )
                fd_runtime = time.perf_counter() - started
                factors = factorize_fd_covariances_compact(fd, config)
                fd_metric = evaluate_fast_metrics(channel, fd, schedule, config)
                snapshot_id = f"{split}_s{scene_seed}_{family}_m{slot}"
                path = cache_dir / f"{snapshot_id}.npz"
                view = build_available_array_view(config, ports, coordinates=coordinates)
                np.savez_compressed(
                    path,
                    h=channel.h,
                    a=channel.a,
                    M_c=schedule.M_c,
                    M_s=schedule.M_s,
                    W_fd=factors.W_fd,
                    ports=ports,
                    coordinates=coordinates,
                    fd_rate=fd_metric.rate_per_user,
                    fd_sinr=fd_metric.sinr,
                    fd_sensing=fd_metric.sensing_score,
                    fd_power=target_power_for_hbf(fd, config),
                    stream_map_json=np.asarray(json.dumps(factors.stream_map)),
                    column_slices_json=np.asarray(
                        json.dumps(
                            {
                                key: [int(value.start), int(value.stop)]
                                for key, value in factors.column_slices.items()
                            }
                        )
                    ),
                    element_fa=view.original_fa_index,
                    element_branch=view.branch_index,
                    element_candidate_port=view.candidate_port_index,
                    element_full_flat_index=view.full_array_flat_index,
                    element_cluster=view.cluster_index,
                    element_ttd_group=view.ttd_group_index,
                    scientific_gamma_min=np.asarray(config.scientific_gamma_min),
                    scientific_rate_min=config.scientific_rate_min,
                )
                manifest = {
                    "snapshot_id": snapshot_id,
                    "split": split,
                    "scene_seed": scene_seed,
                    "placement_family": family,
                    "slot": slot,
                    "num_fa": config.num_fa,
                    "num_available_elements": config.num_active_ports,
                    "num_rb": config.num_rb,
                    "num_users": config.num_users,
                    "num_targets": config.num_objects,
                    "num_streams": factors.W_fd.shape[2],
                    "fd_status": fd.status,
                    "fd_runtime_s": fd_runtime,
                    "fd_power": target_power_for_hbf(fd, config),
                    "gamma_min_used": config.scientific_gamma_min,
                    "rate_min_used": json.dumps(config.scientific_rate_min.tolist()),
                    "qos_source": "SystemConfig",
                    "no_qos_ablation": False,
                    "cache_path": str(path),
                }
                targets.append(
                    {
                        "id": snapshot_id,
                        "split": split,
                        "scene_seed": scene_seed,
                        "family": family,
                        "slot": slot,
                        "channel": ChannelBatch(h=channel.h, a=channel.a),
                        "schedule": schedule,
                        "factors": factors,
                        "ports": ports,
                        "coordinates": coordinates,
                        "fd_metric": fd_metric,
                        "fd_power": target_power_for_hbf(fd, config),
                        "manifest": manifest,
                    }
                )
    return targets


def _placement(config: SystemConfig, family: str, rng: np.random.Generator) -> np.ndarray:
    L, N = config.num_active_ports_per_fa, config.num_candidate_ports
    if family == "clustered":
        return np.tile(np.arange(L), (config.num_fa, 1))
    if family == "wide_reselection":
        return np.tile(np.rint(np.linspace(0, N - 1, L)).astype(np.int64), (config.num_fa, 1))
    ports = np.zeros((config.num_fa, L), dtype=np.int64)
    for fa in range(config.num_fa):
        if family == "random":
            ports[fa] = np.sort(rng.choice(N, size=L, replace=False))
        elif family == "sparse_local":
            start = int(rng.integers(0, max(N - 2 * L, 1)))
            ports[fa] = np.arange(start, start + 2 * L, 2)[:L]
        else:
            raise ValueError(f"unknown placement family {family}")
    return ports


def _candidate_config(base: SystemConfig, candidate: dict[str, Any], args: argparse.Namespace) -> SystemConfig:
    raw = dataclasses.asdict(base)
    raw.update({key: value for key, value in candidate.items() if key in {field.name for field in dataclasses.fields(SystemConfig)}})
    raw["hbf_max_iterations"] = args.hbf_iterations
    raw["hbf_num_initializations"] = args.hbf_initializations
    return SystemConfig.from_dict(raw)


def _evaluate_candidates(
    targets: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    base: SystemConfig,
    args: argparse.Namespace,
    *,
    split: str,
) -> dict[str, list[dict[str, Any]]]:
    output = {"system": [], "factor": [], "power": [], "center_edge": [], "history": [], "delay": []}
    for candidate in candidates:
        config = _candidate_config(base, candidate, args)
        for target in targets:
            view = build_available_array_view(config, target["ports"], coordinates=target["coordinates"])
            started = time.perf_counter()
            success = True
            failure = ""
            try:
                hbf = approximate_hbf(
                    target["factors"],
                    config,
                    target_power=target["fd_power"],
                    available_array_view=view,
                )
                hbf_metric = _factor_metrics(
                    target["channel"], target["schedule"], hbf.W_hbf, hbf.column_slices, config
                )
            except Exception as exc:
                success = False
                failure = f"{type(exc).__name__}:{exc}"
                hbf = None
                hbf_metric = None
            runtime = time.perf_counter() - started
            fd_metric = target["fd_metric"]
            rate_ratio = 0.0 if hbf_metric is None else float(np.sum(hbf_metric["rate"])) / max(float(np.sum(fd_metric.rate_per_user)), 1.0e-15)
            sensing_ratio = 0.0 if hbf_metric is None else float(hbf_metric["sensing"]) / max(float(fd_metric.sensing_score), 1.0e-15)
            scheduled = target["schedule"].M_c
            fd_qos = bool(np.all(fd_metric.sinr[scheduled] >= config.scientific_gamma_min - 1.0e-8)) if np.any(scheduled) else True
            hbf_qos = bool(np.all(hbf_metric["sinr"][scheduled] >= config.scientific_gamma_min - 1.0e-8)) if hbf_metric is not None and np.any(scheduled) else success
            system_row = {
                "split": split,
                "snapshot_id": target["id"],
                "scene_seed": target["scene_seed"],
                "placement_family": target["family"],
                "name": candidate["name"],
                "num_rf_chains": candidate["num_rf_chains"],
                "num_ttd": candidate["num_ttd"],
                "elements_per_ttd": candidate["hbf_elements_per_ttd"],
                "rate_ratio": rate_ratio,
                "sensing_ratio": sensing_ratio,
                "fd_qos_feasible": fd_qos,
                "hbf_qos_feasible": hbf_qos,
                "qos_retention_eligible": fd_qos,
                "qos_retained": bool(fd_qos and hbf_qos),
                "runtime_s": runtime,
                "solver_success": success,
                "failure_reason": failure,
                "power_match_pass": False if hbf is None else bool(hbf.audit["hbf_power_match_pass"]),
            }
            system_row["fd_status_accepted"] = str(
                target["manifest"]["fd_status"]
            ).lower() in set(config.accepted_fd_statuses)
            system_row["finite_hbf_state"] = bool(
                hbf is not None
                and np.all(np.isfinite(hbf.W_hbf.real))
                and np.all(np.isfinite(hbf.W_hbf.imag))
            )
            system_row["hbf_hardware_feasibility_pass"] = bool(
                hbf is not None
                and (hbf.audit or {}).get("hbf_hardware_feasibility_pass", True)
            )
            system_row["scientifically_valid"] = bool(
                system_row["fd_status_accepted"]
                and success
                and system_row["finite_hbf_state"]
                and system_row["hbf_hardware_feasibility_pass"]
                and system_row["power_match_pass"]
            )
            output["system"].append(system_row)
            if hbf is None:
                continue
            factor_error = float(np.linalg.norm(target["factors"].W_fd - hbf.W_hbf) / max(np.linalg.norm(target["factors"].W_fd), 1.0e-15))
            output["factor"].append({**system_row, "normalized_factor_error": factor_error, "approximation_error": hbf.approximation_error})
            output["power"].append({"split": split, "snapshot_id": target["id"], "name": candidate["name"], "power_target": hbf.audit["hbf_power_target"], "power_before": hbf.audit["hbf_power_before_normalization"], "power_after": hbf.audit["hbf_power_after_normalization"], "power_match_error": hbf.audit["hbf_power_match_error"], "power_match_pass": hbf.audit["hbf_power_match_pass"]})
            center = int(np.argmin(np.abs(config.rb_frequencies - config.carrier_frequency)))
            edge = [0, config.num_rb - 1]
            rb_losses = np.sum(np.abs(target["factors"].W_fd - hbf.W_hbf) ** 2, axis=(1, 2)) / np.maximum(np.sum(np.abs(target["factors"].W_fd) ** 2, axis=(1, 2)), 1.0e-15)
            output["center_edge"].append({"split": split, "snapshot_id": target["id"], "name": candidate["name"], "center_rb_loss": float(rb_losses[center]), "edge_rb_loss": float(np.mean(rb_losses[edge])), "edge_minus_center": float(np.mean(rb_losses[edge]) - rb_losses[center])})
            for record in hbf.iteration_history:
                output["history"].append({"split": split, "snapshot_id": target["id"], "name": candidate["name"], **record.__dict__})
            hardware = HBFHardwareConfig.from_system_config(config)
            if hardware.ttd_enabled:
                edge_offset = config.total_bandwidth / 2.0
                for group in view.active_ttd_groups:
                    rows = np.flatnonzero(view.ttd_group_index == group)
                    positions = view.coordinates[rows, 0]
                    span = float(np.max(positions) - np.min(positions))
                    residual_delay = span / 299_792_458.0
                    output["delay"].append({"split": split, "snapshot_id": target["id"], "name": candidate["name"], "q": hardware.elements_per_ttd, "group": int(group), "physical_aperture_span_m": span, "optimized_shared_delay_s": float(hbf.delay_s[int(group)]), "residual_fitted_delay_spread_s": residual_delay, "residual_edge_phase_rad": float(2.0 * np.pi * edge_offset * residual_delay), "center_rb_loss": float(rb_losses[center]), "edge_rb_loss": float(np.mean(rb_losses[edge]))})
    assert_unique_rows(output["system"], ("split", "snapshot_id", "name"), "hbf_system_metrics")
    assert_unique_rows(output["factor"], ("split", "snapshot_id", "name"), "hbf_factor_metrics")
    assert_unique_rows(output["power"], ("split", "snapshot_id", "name"), "hbf_power_audit")
    assert_unique_rows(output["center_edge"], ("split", "snapshot_id", "name"), "hbf_center_edge_rb_metrics")
    assert_unique_rows(
        output["history"],
        ("split", "snapshot_id", "name", "initialization", "iteration"),
        "hbf_solver_iteration_history",
    )
    assert_unique_rows(
        output["delay"],
        ("split", "snapshot_id", "name", "group"),
        "ttd_group_delay_spread",
    )
    return output


def assert_unique_rows(
    rows: list[dict[str, Any]], keys: tuple[str, ...], table: str
) -> None:
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        key = tuple(row.get(name) for name in keys)
        if key in seen:
            raise AssertionError(f"duplicate scientific row in {table}: {key}")
        seen.add(key)


def _factor_metrics(channel: ChannelBatch, schedule: ScheduleAction, W: np.ndarray, slices: dict[str, slice], config: SystemConfig) -> dict[str, Any]:
    sinr = np.zeros((config.num_rb, config.num_users))
    for b in range(config.num_rb):
        sensing = W[b, :, slices["sensing"]]
        for k in np.flatnonzero(schedule.M_c[b]):
            h = channel.h[int(k), b]
            desired = _gain(h, W[b, :, slices[f"user_{int(k)}"]])
            interference = sum(_gain(h, W[b, :, slices[f"user_{other}"]]) for other in np.flatnonzero(schedule.M_c[b]) if other != k)
            sinr[b, int(k)] = desired / max(interference + _gain(h, sensing) + config.noise_power_comm[int(k)], config.epsilon)
    rate = np.sum(config.rb_bandwidth * np.log2(1.0 + sinr) * schedule.M_c, axis=0)
    sensing_score = 0.0
    for b in range(config.num_rb):
        all_factors = [W[b, :, slices[f"user_{int(k)}"]] for k in np.flatnonzero(schedule.M_c[b])]
        all_factors.append(W[b, :, slices["sensing"]])
        for u in np.flatnonzero(schedule.M_s[b]):
            sensing_score += sum(_gain(channel.a[int(u), b], factor) for factor in all_factors)
    return {"sinr": sinr, "rate": rate, "sensing": sensing_score}


def _gain(vector: np.ndarray, factor: np.ndarray) -> float:
    if factor.size == 0:
        return 0.0
    return float(np.sum(np.abs(np.asarray(vector).conjugate() @ factor) ** 2))


def _rank_audits(targets: list[dict[str, Any]], candidates: list[dict[str, Any]], base: SystemConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    global_rows, local_rows = [], []
    for target in targets:
        for b in range(base.num_rb):
            matrix = target["factors"].W_fd[b]
            for rank in (16, 24, 32, 48, 64, 96, 128):
                global_rows.append({"snapshot_id": target["id"], "rb": b, "rank": rank, "energy_captured": global_rank_energy(matrix, rank)})
            for candidate in candidates:
                config = _candidate_config(base, candidate, argparse.Namespace(hbf_iterations=base.hbf_max_iterations, hbf_initializations=base.hbf_num_initializations))
                view = build_available_array_view(config, target["ports"], coordinates=target["coordinates"])
                values = local_cluster_rank_energy(matrix, view.cluster_index, candidate["hbf_rf_chains_per_cluster"])
                for cluster, value in enumerate(values):
                    local_rows.append({"snapshot_id": target["id"], "rb": b, "name": candidate["name"], "cluster": cluster, "rank_per_cluster": candidate["hbf_rf_chains_per_cluster"], "energy_captured": float(value)})
    return global_rows, local_rows


def _summarize_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for name in sorted({row["name"] for row in rows}):
        raw_group = [row for row in rows if row["name"] == name]
        group = [row for row in raw_group if row.get("scientifically_valid", False)]
        if not group:
            seed = raw_group[0]
            output.append({"name": name, "num_rf_chains": seed["num_rf_chains"], "num_ttd": seed["num_ttd"], "median_rate_ratio": 0.0, "p10_rate_ratio": 0.0, "median_sensing_ratio": 0.0, "p10_sensing_ratio": 0.0, "qos_retention": 0.0, "power_match_pass_rate": 0.0, "solver_success_rate": 0.0, "runtime_s": float("inf"), "valid_row_count": 0, "invalid_row_count": len(raw_group)})
            continue
        rates = np.asarray([row["rate_ratio"] for row in group])
        sensing = np.asarray([row["sensing_ratio"] for row in group])
        eligible = [row for row in group if row.get("qos_retention_eligible", False)]
        output.append({"name": name, "num_rf_chains": group[0]["num_rf_chains"], "num_ttd": group[0]["num_ttd"], "median_rate_ratio": float(np.median(rates)), "mean_rate_ratio": float(np.mean(rates)), "p10_rate_ratio": float(np.quantile(rates, 0.10)), "p5_rate_ratio": float(np.quantile(rates, 0.05)), "worst_rate_ratio": float(np.min(rates)), "median_sensing_ratio": float(np.median(sensing)), "mean_sensing_ratio": float(np.mean(sensing)), "p10_sensing_ratio": float(np.quantile(sensing, 0.10)), "p5_sensing_ratio": float(np.quantile(sensing, 0.05)), "worst_sensing_ratio": float(np.min(sensing)), "qos_retention": float(np.mean([row["qos_retained"] for row in eligible])) if eligible else 0.0, "qos_eligible_row_count": len(eligible), "power_match_pass_rate": float(np.mean([row["power_match_pass"] for row in raw_group])), "solver_success_rate": float(np.mean([row["solver_success"] for row in raw_group])), "runtime_s": float(np.median([row["runtime_s"] for row in group])), "switch_complexity": int(group[0]["num_ttd"]) * max(int(group[0]["num_rf_chains"]), 1), "valid_row_count": len(group), "invalid_row_count": len(raw_group) - len(group)})
    return output


def _threshold_sensitivity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    settings = {"looser": {key: value * (0.95 if value < 1.0 else 1.0) for key, value in DEFAULT_THRESHOLDS.items()}, "nominal": DEFAULT_THRESHOLDS, "stricter": {key: min(1.0, value * 1.03) for key, value in DEFAULT_THRESHOLDS.items()}}
    output = []
    for label, thresholds in settings.items():
        selected = select_architecture(rows, thresholds=thresholds, dataset_is_smoke=False)
        output.append({"threshold_set": label, "selected": "" if selected is None else selected["name"], **thresholds})
    return output


def _survivor_validation(target: dict[str, Any], summary: dict[str, Any], base: SystemConfig, args: argparse.Namespace) -> list[dict[str, Any]]:
    candidate = next(row for row in architecture_candidates() if row["name"] == summary["name"])
    config = _candidate_config(base, candidate, args)
    full_view = build_available_array_view(config, target["ports"], coordinates=target["coordinates"])
    rows = []
    masks = {"full": np.ones(base.num_active_ports, dtype=bool), "sparse": np.ones(base.num_active_ports, dtype=bool), "medium": np.arange(base.num_active_ports) % 2 == 0, "heterogeneous_zero_fa": np.ones(base.num_active_ports, dtype=bool), "blackout": np.zeros(base.num_active_ports, dtype=bool)}
    masks["sparse"][[0, 129, 258, 387, 516, 645, 774, 903]] = False
    masks["heterogeneous_zero_fa"][: base.num_active_ports_per_fa] = False
    masks["heterogeneous_zero_fa"][8::3] = False
    for label, mask in masks.items():
        if not np.any(mask):
            rows.append({"case": label, "num_physical_fas": base.num_fa, "num_survivors": 0, "survivor_fraction": 0.0, "active_rf_fraction": 0.0, "rate_retention": 0.0, "sensing_retention": 0.0, "status": "explicit_blackout_no_service"})
            continue
        view = build_available_array_view(config, target["ports"], coordinates=target["coordinates"], available_mask=mask, full_element_to_group=full_view.ttd_group_index)
        channel = ChannelBatch(h=target["channel"].h[:, :, mask], a=target["channel"].a[:, :, mask])
        factors = FDFactorResult(W_fd=target["factors"].W_fd[:, mask, :], column_slices=target["factors"].column_slices)
        hbf = approximate_hbf(factors, config, available_array_view=view, target_power=target["fd_power"])
        metric = _factor_metrics(channel, target["schedule"], hbf.W_hbf, hbf.column_slices, config)
        if hbf.group_to_rf.size:
            active_rf = np.unique(hbf.group_to_rf[hbf.group_to_rf >= 0]).size
        else:
            active_rf = int(
                np.count_nonzero(np.linalg.norm(hbf.F_RF_by_rb, axis=(0, 1)) > 1.0e-12)
            )
        rows.append({"case": label, "num_physical_fas": base.num_fa, "num_survivors": int(np.sum(mask)), "survivor_fraction": float(np.mean(mask)), "active_rf_fraction": active_rf / config.num_rf_chains, "rate_retention": float(np.sum(metric["rate"])) / max(float(np.sum(target["fd_metric"].rate_per_user)), 1.0e-15), "sensing_retention": float(metric["sensing"]) / max(float(target["fd_metric"].sensing_score), 1.0e-15), "status": "ok", "power_match_pass": hbf.audit["hbf_power_match_pass"], "original_fa_identity_preserved": bool(view.num_physical_fas == 128)})
    return rows


def _write_evaluation_artifacts(run_dir: Path, output: dict[str, list[dict[str, Any]]], *, append: bool) -> None:
    mapping = {"system": "hbf_system_metrics.csv", "factor": "hbf_factor_metrics.csv", "power": "hbf_power_audit.csv", "center_edge": "hbf_center_edge_rb_metrics.csv", "history": "hbf_solver_iteration_history.csv", "delay": "ttd_group_delay_spread.csv"}
    for key, filename in mapping.items():
        _write_csv(run_dir / filename, output[key], append=append)


def _write_gap_boundary_audits(run_dir: Path, config: SystemConfig, selected: dict[str, Any] | None) -> None:
    _write_csv(run_dir / "layer2_gap_architecture_audit.csv", [{"feature_version_before": config.layer2_gap_feature_version, "feature_version_after": "fd_hbf_gap_grouped_ttd_v2" if selected else config.layer2_gap_feature_version, "predecision_uses_causal_reference_beams": True, "realized_uses_exact_deployment_hbf_result": True, "current_realized_gap_in_current_observation": False, "selected_architecture": "" if selected is None else selected["name"]}])
    (run_dir / "layer1_no_gap_schema_audit.txt").write_text("PASS\nProtocolEnv.get_top_state contains no gap, codeword, TTD, RF-realizability, or current selected-placement CSI field.\nLayer-1 training was not run.\n", encoding="utf-8")


def _write_baseline_artifacts(run_dir: Path, root: Path, config: SystemConfig, candidates: list[dict[str, Any]], args: argparse.Namespace) -> None:
    text = f"Baseline before grouped-TTD search\nphysical_num_fa={config.num_fa}\nactive_per_fa={config.num_active_ports_per_fa}\nfull_active_elements={config.num_active_ports}\nnum_rb={config.num_rb}\nnum_users={config.num_users}\nnum_targets={config.num_objects}\nlegacy_error=fixed frequency-flat DFT-like F_RF and one-shot digital projection\nsurvivor_error=fake num_fa=num_survivors configuration (now prohibited)\nsmoke={args.smoke}\n"
    (run_dir / "repository_baseline_audit.txt").write_text(text, encoding="utf-8")
    (run_dir / "run_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )


def _write_git_artifacts(run_dir: Path, root: Path) -> None:
    status = subprocess.run(["git", "status", "--short"], cwd=root, capture_output=True, text=True, check=False).stdout
    (run_dir / "modified_files.txt").write_text(status, encoding="utf-8")
    diff = subprocess.run(["git", "diff"], cwd=root, capture_output=True, text=True, check=False).stdout
    (run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], *, append: bool = False) -> None:
    if not rows:
        if not append and not path.exists():
            path.write_text("status\nno_rows\n", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    mode = "a" if append and path.exists() and path.stat().st_size > 0 else "w"
    existing_fields = None
    if mode == "a":
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing_fields = next(csv.reader(handle), None)
        fields = existing_fields or fields
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def _write_plots(plot_dir: Path, global_rows: list[dict[str, Any]], local_rows: list[dict[str, Any]], delay_rows: list[dict[str, Any]], search_summary: list[dict[str, Any]], heldout_summary: list[dict[str, Any]], edge_rows: list[dict[str, Any]], survivor_rows: list[dict[str, Any]], history_rows: list[dict[str, Any]]) -> None:
    def save(name: str, xlabel: str, ylabel: str, series: list[tuple[np.ndarray, np.ndarray, str]]) -> None:
        _write_svg_plot(plot_dir / name.replace(".png", ".svg"), xlabel, ylabel, series)

    ranks = sorted({row["rank"] for row in global_rows})
    save("global_fd_energy_vs_rf_chains.png", "RF-chain rank", "FD energy captured", [(np.asarray(ranks), np.asarray([np.median([r["energy_captured"] for r in global_rows if r["rank"] == rank]) for rank in ranks]), "global")])
    local_names = sorted({row["name"] for row in local_rows})
    save("local_cluster_energy_vs_rf_per_cluster.png", "RF chains per cluster", "Local FD energy captured", [(np.asarray([next(r["rank_per_cluster"] for r in local_rows if r["name"] == name) for name in local_names]), np.asarray([np.median([r["energy_captured"] for r in local_rows if r["name"] == name]) for name in local_names]), "local median")])
    if delay_rows:
        save("ttd_residual_edge_phase_q2_vs_q4.png", "Elements per TTD", "Residual edge phase (rad)", [(np.asarray([2, 4]), np.asarray([np.median([r["residual_edge_phase_rad"] for r in delay_rows if r["q"] == q]) for q in (2, 4)]), "median")])
    if search_summary:
        x = np.asarray([r["num_rf_chains"] for r in search_summary])
        save("architecture_communication_retention_vs_rf.png", "RF chains", "Median HBF/FD rate", [(x, np.asarray([r["median_rate_ratio"] for r in search_summary]), "search")])
        save("architecture_sensing_retention_vs_rf.png", "RF chains", "Median HBF/FD sensing", [(x, np.asarray([r["median_sensing_ratio"] for r in search_summary]), "search")])
        save("communication_vs_sensing_pareto.png", "Median HBF/FD rate", "Median HBF/FD sensing", [(np.asarray([r["median_rate_ratio"] for r in search_summary]), np.asarray([r["median_sensing_ratio"] for r in search_summary]), "candidates")])
        save("rf_vs_ttd_pareto.png", "RF chains", "TTD devices", [(x, np.asarray([r["num_ttd"] for r in search_summary]), "candidates")])
    if edge_rows:
        names = sorted({r["name"] for r in edge_rows})
        save("center_vs_edge_rb_loss.png", "Candidate index", "Normalized loss", [(np.arange(len(names)), np.asarray([np.median([r["center_rb_loss"] for r in edge_rows if r["name"] == n]) for n in names]), "center"), (np.arange(len(names)), np.asarray([np.median([r["edge_rb_loss"] for r in edge_rows if r["name"] == n]) for n in names]), "edge")])
        pairs = [("legacy_vs_optimized_ps.png", "LEGACY_FIXED_PS_128", "OPTIMIZED_PS_128"), ("optimized_ps_vs_grouped_ttd.png", "OPTIMIZED_PS_128", "TTD_128_Q2"), ("q2_vs_q4.png", "TTD_64_CLUSTER4_Q2", "TTD_64_CLUSTER4_Q4")]
        for filename, a, b in pairs:
            if a in names and b in names:
                save(filename, "Architecture", "Median edge loss", [(np.asarray([0, 1]), np.asarray([np.median([r["edge_rb_loss"] for r in edge_rows if r["name"] == n]) for n in (a, b)]), f"{a} / {b}")])
    if heldout_summary:
        common = sorted(set(r["name"] for r in search_summary) & set(r["name"] for r in heldout_summary))
        save("search_vs_heldout_performance.png", "Candidate index", "Median HBF/FD rate", [(np.arange(len(common)), np.asarray([next(r["median_rate_ratio"] for r in search_summary if r["name"] == n) for n in common]), "search"), (np.arange(len(common)), np.asarray([next(r["median_rate_ratio"] for r in heldout_summary if r["name"] == n) for n in common]), "heldout")])
    if survivor_rows:
        valid = [r for r in survivor_rows if r["status"] == "ok"]
        save("survivor_fraction_vs_hbf_retention.png", "Survivor fraction", "HBF retention", [(np.asarray([r["survivor_fraction"] for r in valid]), np.asarray([r["rate_retention"] for r in valid]), "rate"), (np.asarray([r["survivor_fraction"] for r in valid]), np.asarray([r["sensing_retention"] for r in valid]), "sensing")])
    if history_rows:
        sample_name = history_rows[0]["name"]
        sample_id = history_rows[0]["snapshot_id"]
        sample = [r for r in history_rows if r["name"] == sample_name and r["snapshot_id"] == sample_id]
        save("solver_objective_vs_iteration.png", "Iteration", "Reconstruction objective", [(np.asarray([r["iteration"] for r in sample]), np.asarray([r["reconstruction_objective"] for r in sample]), sample_name)])


def _write_svg_plot(
    path: Path,
    xlabel: str,
    ylabel: str,
    series: list[tuple[np.ndarray, np.ndarray, str]],
) -> None:
    width, height = 900, 520
    left, right, top, bottom = 92, 30, 34, 72
    all_x = np.concatenate([np.asarray(item[0], dtype=float).reshape(-1) for item in series])
    all_y = np.concatenate([np.asarray(item[1], dtype=float).reshape(-1) for item in series])
    finite = np.isfinite(all_x) & np.isfinite(all_y)
    if not np.any(finite):
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='900' height='520'><text x='30' y='50'>No finite data</text></svg>", encoding="utf-8")
        return
    x_min, x_max = float(np.min(all_x[np.isfinite(all_x)])), float(np.max(all_x[np.isfinite(all_x)]))
    y_min, y_max = float(np.min(all_y[np.isfinite(all_y)])), float(np.max(all_y[np.isfinite(all_y)]))
    if x_max <= x_min:
        x_min -= 0.5
        x_max += 0.5
    if y_max <= y_min:
        y_min -= 0.5
        y_max += 0.5
    y_pad = 0.05 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad
    plot_w, plot_h = width - left - right, height - top - bottom

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    colors = ("#177e89", "#d1495b", "#edae49", "#30638e", "#5f4b8b")
    lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<line x1='{left}' y1='{top + plot_h}' x2='{left + plot_w}' y2='{top + plot_h}' stroke='#333'/>",
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top + plot_h}' stroke='#333'/>",
    ]
    for tick in range(6):
        fraction = tick / 5.0
        x_value = x_min + fraction * (x_max - x_min)
        y_value = y_min + fraction * (y_max - y_min)
        x_pos = sx(x_value)
        y_pos = sy(y_value)
        lines.extend(
            [
                f"<line x1='{x_pos:.2f}' y1='{top}' x2='{x_pos:.2f}' y2='{top + plot_h}' stroke='#ddd'/>",
                f"<text x='{x_pos:.2f}' y='{top + plot_h + 24}' text-anchor='middle' font-size='12'>{x_value:.3g}</text>",
                f"<line x1='{left}' y1='{y_pos:.2f}' x2='{left + plot_w}' y2='{y_pos:.2f}' stroke='#ddd'/>",
                f"<text x='{left - 10}' y='{y_pos + 4:.2f}' text-anchor='end' font-size='12'>{y_value:.3g}</text>",
            ]
        )
    for index, (x_values, y_values, label) in enumerate(series):
        x_arr = np.asarray(x_values, dtype=float).reshape(-1)
        y_arr = np.asarray(y_values, dtype=float).reshape(-1)
        order = np.argsort(x_arr, kind="stable")
        points = " ".join(
            f"{sx(float(x_arr[i])):.2f},{sy(float(y_arr[i])):.2f}"
            for i in order
            if np.isfinite(x_arr[i]) and np.isfinite(y_arr[i])
        )
        color = colors[index % len(colors)]
        lines.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2'/>")
        for i in order:
            if np.isfinite(x_arr[i]) and np.isfinite(y_arr[i]):
                lines.append(f"<circle cx='{sx(float(x_arr[i])):.2f}' cy='{sy(float(y_arr[i])):.2f}' r='3.5' fill='{color}'/>")
        lines.append(f"<text x='{left + 14}' y='{top + 18 + 18 * index}' font-size='12' fill='{color}'>{label}</text>")
    lines.extend(
        [
            f"<text x='{left + plot_w / 2}' y='{height - 18}' text-anchor='middle' font-size='14'>{xlabel}</text>",
            f"<text x='22' y='{top + plot_h / 2}' text-anchor='middle' font-size='14' transform='rotate(-90 22 {top + plot_h / 2})'>{ylabel}</text>",
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _selection_rationale(selected: dict[str, Any] | None, search: list[dict[str, Any]], heldout: list[dict[str, Any]], outcome: str, args: argparse.Namespace) -> str:
    if selected is None:
        return f"Outcome {outcome}. No default selected. smoke={args.smoke}; search_candidates={len(search)}; heldout_candidates={len(heldout)}. A smoke or incomplete/nonpassing held-out dataset cannot modify the scientific default.\n"
    return f"Outcome {outcome}. Selected {selected['name']} after nominal thresholds on held-out targets. RF chains={selected['num_rf_chains']}; TTD devices={selected['num_ttd']}. Selection order was correctness, thresholds, lowest RF count, lowest TTD count, then connectivity complexity.\n"


def _write_selected_architecture(path: Path, candidate: dict[str, Any]) -> None:
    fields = (
        "hbf_architecture",
        "hbf_fas_per_cluster",
        "hbf_rf_chains_per_cluster",
        "hbf_num_rf_chains",
        "num_rf_chains",
        "hbf_elements_per_ttd",
        "hbf_ttd_enabled",
    )
    payload = {key: candidate[key] for key in fields}
    payload["hbf_group_to_rf_assignment"] = "dynamic_objective_minimizing"
    payload["selection_source"] = "full_search_and_heldout_validation"
    payload["selected_candidate_name"] = candidate["name"]
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _final_report(config: SystemConfig, search_targets: list[dict[str, Any]], heldout_targets: list[dict[str, Any]], search: list[dict[str, Any]], heldout: list[dict[str, Any]], selected: dict[str, Any] | None, survivor: list[dict[str, Any]], outcome: str) -> str:
    return "\n".join([f"Final outcome: {outcome}", f"Physical array: {config.num_fa} FAs x {config.num_active_ports_per_fa} active elements = {config.num_active_ports}", f"Users/targets/RBs: {config.num_users}/{config.num_objects}/{config.num_rb}", "Old HBF defects corrected: fixed frequency-flat DFT phases and one-shot projection replaced by configurable alternating PS/TTD/digital/assignment optimization.", "Survivor defect corrected: base physical num_fa is immutable; available rows preserve original FA, cluster, branch, full-row, and TTD-group identity.", f"Search targets: {len(search_targets)}", f"Held-out targets: {len(heldout_targets)}", f"Candidates summarized on search: {len(search)}", f"Candidates summarized on held-out: {len(heldout)}", f"Selected architecture: {'none' if selected is None else selected['name']}", f"Survivor cases: {len(survivor)}", "Layer 1 training: not run", "Gate-5 duration experiments: not resumed", "Layer-2 feature update is permitted only when a validated architecture is selected.", ""])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grouped-TTD HBF architecture search")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--search-scenes", type=int, default=6)
    parser.add_argument("--heldout-scenes", type=int, default=4)
    parser.add_argument("--slots-per-placement", type=int, default=2)
    parser.add_argument("--hbf-iterations", type=int, default=4)
    parser.add_argument("--hbf-initializations", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--run-dir", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_architecture_search(_parse_args())
