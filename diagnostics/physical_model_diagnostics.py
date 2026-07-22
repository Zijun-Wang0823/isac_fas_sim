from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from channels.geometry import LIGHT_SPEED
from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.ports import default_port_indices, index_to_coordinate
from core.types import SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from policies.structured_top_action import (
    StructuredTopAction,
    sample_structured_local_move,
    structured_action_to_top_action,
)
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full-scale near-field/wideband/reduced-FD diagnostics."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "physical_diagnostics")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--port-sensitivity-actions", type=int, default=3)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--skip-fd", action="store_true")
    parser.add_argument("--skip-port-sensitivity", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    apply_qos_to_args(args, config)
    rng = np.random.default_rng(args.seed)

    user_positions, object_positions = diagnostic_positions(config)
    env = ProtocolEnv(
        config=config,
        user_positions=user_positions,
        object_positions=object_positions,
        channel_seed=args.seed,
        fd_backend="large_array_reduced_sdp",
        gamma_min=args.gamma_min,
    )
    ports = default_port_indices(config)
    port_coordinates = index_to_coordinate(ports, config)
    channel = generate_wideband_nearfield_channel(
        port_coordinates,
        user_positions,
        object_positions,
        config,
        scatterer_positions_comm=env._comm_scatterer_positions(),
        scatterer_positions_sensing=env._sensing_scatterer_positions(),
        scatterer_gains_comm=env._comm_scatterer_gains(),
        scatterer_gains_sensing=env._sensing_scatterer_gains(),
        random_seed=args.seed,
    )

    aperture = aperture_diagnostics(config, port_coordinates, user_positions, object_positions)
    wideband = wideband_diagnostics(
        config,
        channel,
        user_positions,
        object_positions,
        port_coordinates,
        env._comm_scatterer_positions(),
        env._sensing_scatterer_positions(),
    )
    fd_audit = {}
    if not args.skip_fd:
        fd_audit = reduced_fd_diagnostic(config, channel, args.gamma_min)
    sensitivity = {}
    if not args.skip_port_sensitivity:
        sensitivity = port_sensitivity_diagnostic(
            config,
            user_positions,
            object_positions,
            args.gamma_min,
            args.seed,
            rng,
            args.port_sensitivity_actions,
        )

    gates = gate_summary(config, ports, aperture, wideband, fd_audit, sensitivity)
    summary = {
        "config": {
            "num_fa": config.num_fa,
            "num_active_ports_per_fa": config.num_active_ports_per_fa,
            "num_active_ports": config.num_active_ports,
            "num_candidate_ports": config.num_candidate_ports,
            "num_rb": config.num_rb,
            "num_users": config.num_users,
            "num_objects": config.num_objects,
            "carrier_frequency": config.carrier_frequency,
            "total_bandwidth": config.total_bandwidth,
            "fd_backend": config.fd_backend,
        },
        "aperture": aperture,
        "wideband": wideband,
        "fd_audit": fd_audit,
        "port_sensitivity": sensitivity,
        "gates": gates,
    }
    summary_path = output_dir / "physical_diagnostics_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(summary), handle, indent=2)
    write_wideband_csv(output_dir / "wideband_metrics.csv", wideband)
    write_plots(output_dir, config, wideband)
    print(f"[diagnostics] wrote {summary_path}")
    print("[diagnostics] gates=" + json.dumps(gates, sort_keys=True))


def diagnostic_positions(config: SystemConfig) -> tuple[np.ndarray, np.ndarray]:
    user_ranges = np.linspace(
        config.user_range_min_m,
        config.user_range_max_m,
        config.num_users,
    )
    user_cross = np.linspace(
        config.cross_range_min_m * 0.55,
        config.cross_range_max_m * 0.55,
        config.num_users,
    )
    user_heights = np.linspace(config.height_min_m, config.height_max_m, config.num_users)
    object_ranges = np.linspace(
        config.object_range_min_m,
        config.object_range_max_m,
        config.num_objects,
    )
    object_cross = np.linspace(
        config.cross_range_min_m * 0.45,
        config.cross_range_max_m * 0.45,
        config.num_objects,
    )
    object_heights = np.linspace(
        config.height_min_m,
        config.height_max_m,
        config.num_objects,
    )
    return (
        np.column_stack([user_ranges, user_cross, user_heights]),
        np.column_stack([object_ranges, object_cross, object_heights]),
    )


def aperture_diagnostics(
    config: SystemConfig,
    port_coordinates: np.ndarray,
    user_positions: np.ndarray,
    object_positions: np.ndarray,
) -> dict[str, Any]:
    extent = np.ptp(port_coordinates, axis=0)
    d_eff = float(np.linalg.norm(extent))
    wavelength = float(LIGHT_SPEED / config.carrier_frequency)
    rayleigh = float(2.0 * d_eff**2 / wavelength)
    reactive = float(0.62 * np.sqrt(d_eff**3 / wavelength))
    positions = np.vstack([user_positions, object_positions])
    ranges = np.linalg.norm(positions, axis=1)
    radiative_near_field = (ranges > reactive) & (ranges < rayleigh)
    return {
        "D_eff_m": d_eff,
        "lambda_c_m": wavelength,
        "rayleigh_distance_m": rayleigh,
        "reactive_boundary_m": reactive,
        "entity_ranges_m": ranges.tolist(),
        "radiative_near_field_flags": radiative_near_field.tolist(),
        "radiative_near_field_fraction": float(np.mean(radiative_near_field)),
    }


def wideband_diagnostics(
    config: SystemConfig,
    channel,
    user_positions: np.ndarray,
    object_positions: np.ndarray,
    port_coordinates: np.ndarray,
    comm_scatterers: np.ndarray | None,
    sensing_scatterers: np.ndarray | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for family, vectors, positions, scatterers in (
        ("user", channel.h, user_positions, comm_scatterers),
        ("target", channel.a, object_positions, sensing_scatterers),
    ):
        for idx in range(vectors.shape[0]):
            rb_vectors = vectors[idx]
            powers = np.sum(np.abs(rb_vectors) ** 2, axis=1)
            edge_corr = vector_correlation(rb_vectors[0], rb_vectors[-1])
            adjacent = [
                vector_correlation(rb_vectors[b], rb_vectors[b + 1])
                for b in range(config.num_rb - 1)
            ]
            center = config.num_rb // 2
            center_beam = rb_vectors[center] / max(np.linalg.norm(rb_vectors[center]), config.epsilon)
            matched_gain = np.sum(np.abs(rb_vectors) ** 2, axis=1)
            center_beam_gain = np.abs(rb_vectors @ np.conjugate(center_beam)) ** 2
            edge_beam_loss_db = float(
                10.0
                * np.log10(
                    max(matched_gain[-1], config.epsilon)
                    / max(center_beam_gain[-1], config.epsilon)
                )
            )
            rows.append(
                {
                    "family": family,
                    "index": idx,
                    "edge_correlation": float(edge_corr),
                    "adjacent_correlation_mean": float(np.mean(adjacent)),
                    "adjacent_correlation_min": float(np.min(adjacent)),
                    "power_mean": float(np.mean(powers)),
                    "power_cv": float(np.std(powers) / max(np.mean(powers), config.epsilon)),
                    "rms_delay_spread_s": path_delay_spread(
                        port_coordinates,
                        positions[idx],
                        None if scatterers is None else scatterers[idx],
                    ),
                    "edge_beam_loss_db": edge_beam_loss_db,
                    "power_per_rb": powers.tolist(),
                    "center_beam_gain_per_rb": center_beam_gain.tolist(),
                }
            )
    return {"entities": rows}


def reduced_fd_diagnostic(config: SystemConfig, channel, gamma_min: float) -> dict[str, Any]:
    csi = extract_csi_summary_features(
        channel.h,
        channel.a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )
    scheduler = HeuristicCSIAwareScheduler(config)
    schedule = scheduler.schedule(
        csi,
        q_buf=np.zeros(config.num_users, dtype=float),
        rate_violation=np.zeros(config.num_users, dtype=float),
        sensing_history=np.zeros(config.num_objects, dtype=float),
    )
    result = solve_fd_reduced_sdp(
        channel,
        schedule,
        config,
        gamma_min=gamma_min,
        materialize_dense=False,
    )
    return {
        **(result.audit or {}),
        "fd_status": result.status,
        "scheduled_comm_per_rb": np.sum(schedule.M_c, axis=1).astype(int).tolist(),
        "scheduled_sensing_per_rb": np.sum(schedule.M_s, axis=1).astype(int).tolist(),
    }


def port_sensitivity_diagnostic(
    config: SystemConfig,
    user_positions: np.ndarray,
    object_positions: np.ndarray,
    gamma_min: float,
    seed: int,
    rng: np.random.Generator,
    num_actions: int,
) -> dict[str, Any]:
    zero_cost_config = dataclasses.replace(
        config,
        movement_power=np.zeros(config.num_fa),
        reward_move_energy_weight=0.0,
    )
    scheduler = HeuristicCSIAwareScheduler(config)
    stay_action = TopAction(default_port_indices(config), config.duration_max)
    candidate_actions = [
        ("stay", stay_action),
        *structured_move_actions(config, rng, num_actions),
    ]
    rows = []
    base_utility = None
    for label, action in candidate_actions:
        env = ProtocolEnv(
            config=zero_cost_config,
            user_positions=user_positions,
            object_positions=object_positions,
            scheduler=scheduler,
            channel_seed=seed,
            fd_backend="large_array_reduced_sdp",
            gamma_min=gamma_min,
        )
        result = env.step_top(action)
        utility = float((result.reward_breakdown or {}).get("isac_utility", result.reward))
        if label == "stay":
            base_utility = utility
        rows.append(
            {
                "label": label,
                "zero_energy_isac_utility": utility,
                "delta_zero_energy_isac_utility": 0.0 if base_utility is None else utility - base_utility,
                "tau_sw": float(result.tau_sw),
                "e_sw": float(result.e_sw),
                "moved_fa_count": int(env.last_switching["moved_fa_count"]),
                "moved_active_port_count": int(env.last_switching["moved_active_port_count"]),
            }
        )

    restored_rows = []
    for row, (_, action) in zip(rows, candidate_actions):
        env = ProtocolEnv(
            config=config,
            user_positions=user_positions,
            object_positions=object_positions,
            scheduler=scheduler,
            channel_seed=seed,
            fd_backend="large_array_reduced_sdp",
            gamma_min=gamma_min,
        )
        result = env.step_top(action)
        restored_rows.append(
            {
                "label": row["label"],
                "reward_with_cost": float(result.reward),
                "movement_cost": float((result.reward_breakdown or {}).get("movement_cost", 0.0)),
            }
        )
    improved = [
        row for row in rows if row["label"] != "stay" and row["delta_zero_energy_isac_utility"] > 0.0
    ]
    worse_with_cost = [
        row for row in restored_rows if row["label"] != "stay" and row["reward_with_cost"] < restored_rows[0]["reward_with_cost"]
    ]
    return {
        "zero_energy_rows": rows,
        "restored_cost_rows": restored_rows,
        "any_move_improves_zero_energy_utility": bool(improved),
        "any_move_worse_with_cost": bool(worse_with_cost),
    }


def structured_move_actions(
    config: SystemConfig,
    rng: np.random.Generator,
    count: int,
) -> list[tuple[str, TopAction]]:
    previous = default_port_indices(config)
    actions = []
    for idx in range(max(int(count), 0)):
        structured = sample_structured_local_move(
            previous,
            config,
            rng,
            force_move=True,
            duration=config.duration_max,
        )
        actions.append(
            (
                f"structured_move_{idx}",
                structured_action_to_top_action(previous, structured, config),
            )
        )
    spread_count = min(config.max_moved_fas_per_epoch, config.num_fa)
    slot_count = min(
        config.max_moved_active_ports_per_fa,
        config.num_active_ports_per_fa,
    )
    if spread_count > 0 and slot_count > 0:
        slots = np.arange(config.num_active_ports_per_fa - slot_count, config.num_active_ports_per_fa)
        actions.append(
            (
                "structured_large_spread",
                structured_action_to_top_action(
                    previous,
                    StructuredTopAction(
                        move_gate=1,
                        moved_fas=np.arange(spread_count, dtype=np.int64),
                        moved_port_slots=[
                            slots.astype(np.int64).copy() for _ in range(spread_count)
                        ],
                        delta_ports=[
                            np.full(slot_count, 8, dtype=np.int64)
                            for _ in range(spread_count)
                        ],
                        duration=config.duration_max,
                    ),
                    config,
                ),
            )
        )
    return actions


def gate_summary(
    config: SystemConfig,
    ports: np.ndarray,
    aperture: dict[str, Any],
    wideband: dict[str, Any],
    fd_audit: dict[str, Any],
    sensitivity: dict[str, Any],
) -> dict[str, bool]:
    entities = wideband["entities"]
    edge_corr = np.asarray([row["edge_correlation"] for row in entities], dtype=float)
    power_cv = np.asarray([row["power_cv"] for row in entities], dtype=float)
    beam_loss = np.asarray([row["edge_beam_loss_db"] for row in entities], dtype=float)
    return {
        "gate1_dimensions": bool(
            config.num_fa == 128
            and config.num_active_ports_per_fa == 8
            and config.num_active_ports == 1024
            and config.num_rb == 24
            and all(np.unique(row).size == 8 for row in ports)
        ),
        "gate2_near_field_fraction": bool(
            aperture["radiative_near_field_fraction"] >= 0.80
        ),
        "gate3_wideband_selectivity": bool(
            np.min(edge_corr) < 0.995
            or np.max(power_cv) > 1.0e-3
            or np.max(beam_loss) > 0.05
        ),
        "gate4_reduced_fd_primary_no_fallback": bool(
            not fd_audit
            or (
                fd_audit.get("fd_backend_used") == "large_array_reduced_sdp"
                and fd_audit.get("fd_fallback_reason", "") == ""
            )
        ),
        "gate5_port_sensitivity": bool(
            not sensitivity
            or (
                sensitivity.get("any_move_improves_zero_energy_utility", False)
                and sensitivity.get("any_move_worse_with_cost", False)
            )
        ),
    }


def vector_correlation(left: np.ndarray, right: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1.0e-30)
    return float(np.abs(np.vdot(left, right)) / denom)


def path_delay_spread(
    port_coordinates: np.ndarray,
    receiver: np.ndarray,
    scatterers: np.ndarray | None,
) -> float:
    reference_port = np.mean(port_coordinates, axis=0)
    lengths = [float(np.linalg.norm(reference_port - receiver))]
    if scatterers is not None:
        for scatterer in np.asarray(scatterers, dtype=float):
            lengths.append(
                float(
                    np.linalg.norm(reference_port - scatterer)
                    + np.linalg.norm(scatterer - receiver)
                )
            )
    delays = np.asarray(lengths, dtype=float) / LIGHT_SPEED
    return float(np.sqrt(np.mean((delays - np.mean(delays)) ** 2)))


def write_wideband_csv(path: Path, wideband: dict[str, Any]) -> None:
    import csv

    fields = [
        "family",
        "index",
        "edge_correlation",
        "adjacent_correlation_mean",
        "adjacent_correlation_min",
        "power_mean",
        "power_cv",
        "rms_delay_spread_s",
        "edge_beam_loss_db",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in wideband["entities"]:
            writer.writerow({field: row[field] for field in fields})


def write_plots(output_dir: Path, config: SystemConfig, wideband: dict[str, Any]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        write_svg_plots(output_dir, config, wideband)
        return

    rb = np.arange(config.num_rb)
    plt.figure(figsize=(9, 4.5))
    for row in wideband["entities"]:
        label = f"{row['family'][0]}{row['index']}"
        powers = np.asarray(row["power_per_rb"], dtype=float)
        plt.plot(rb, powers / max(np.mean(powers), config.epsilon), label=label, linewidth=1.0)
    plt.xlabel("RB index")
    plt.ylabel("normalized channel power")
    plt.tight_layout()
    plt.savefig(output_dir / "wideband_power_variation.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    labels = [f"{row['family'][0]}{row['index']}" for row in wideband["entities"]]
    edge = [row["edge_correlation"] for row in wideband["entities"]]
    adjacent = [row["adjacent_correlation_mean"] for row in wideband["entities"]]
    x = np.arange(len(labels))
    width = 0.38
    plt.bar(x - width / 2, edge, width, label="edge RB")
    plt.bar(x + width / 2, adjacent, width, label="adjacent RB mean")
    plt.xticks(x, labels)
    plt.ylim(0.0, 1.05)
    plt.ylabel("channel correlation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "wideband_correlations.png", dpi=160)
    plt.close()


def write_svg_plots(output_dir: Path, config: SystemConfig, wideband: dict[str, Any]) -> None:
    entities = wideband["entities"]
    width, height = 860, 420
    margin = 54
    rb_count = config.num_rb
    colors = [
        "#2563eb",
        "#16a34a",
        "#dc2626",
        "#7c3aed",
        "#0891b2",
        "#ca8a04",
        "#4f46e5",
        "#059669",
        "#be123c",
        "#9333ea",
    ]
    series_paths = []
    for idx, row in enumerate(entities):
        powers = np.asarray(row["power_per_rb"], dtype=float)
        normalized = powers / max(float(np.mean(powers)), config.epsilon)
        y_min = min(0.995, float(np.min(normalized)))
        y_max = max(1.005, float(np.max(normalized)))
        points = []
        for b, value in enumerate(normalized):
            x = margin + b * (width - 2 * margin) / max(rb_count - 1, 1)
            y = height - margin - (value - y_min) * (height - 2 * margin) / max(y_max - y_min, 1.0e-12)
            points.append(f"{x:.2f},{y:.2f}")
        color = colors[idx % len(colors)]
        series_paths.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
            f'stroke-width="1.5"><title>{row["family"]} {row["index"]}</title></polyline>'
        )
    power_svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="Wideband channel power variation">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#555"/>',
            f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#555"/>',
            '<text x="430" y="400" text-anchor="middle" font-size="13">RB index</text>',
            '<text x="18" y="210" text-anchor="middle" transform="rotate(-90 18 210)" font-size="13">normalized power</text>',
            *series_paths,
            "</svg>",
        ]
    )
    (output_dir / "wideband_power_variation.svg").write_text(power_svg, encoding="utf-8")

    labels = [f"{row['family'][0]}{row['index']}" for row in entities]
    edge = np.asarray([row["edge_correlation"] for row in entities], dtype=float)
    adjacent = np.asarray([row["adjacent_correlation_mean"] for row in entities], dtype=float)
    bar_width = (width - 2 * margin) / max(len(labels), 1)
    bars = []
    for idx, label in enumerate(labels):
        x0 = margin + idx * bar_width
        for offset, value, color in ((0.18, edge[idx], "#2563eb"), (0.52, adjacent[idx], "#16a34a")):
            x = x0 + offset * bar_width
            h = value * (height - 2 * margin)
            y = height - margin - h
            bars.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width*0.28:.2f}" '
                f'height="{h:.2f}" fill="{color}"><title>{label}: {value:.4f}</title></rect>'
            )
        bars.append(
            f'<text x="{x0 + 0.5 * bar_width:.2f}" y="{height - margin + 18}" '
            f'text-anchor="middle" font-size="11">{label}</text>'
        )
    corr_svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="Wideband channel correlations">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#555"/>',
            f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#555"/>',
            '<text x="430" y="400" text-anchor="middle" font-size="13">entity</text>',
            '<text x="18" y="210" text-anchor="middle" transform="rotate(-90 18 210)" font-size="13">correlation</text>',
            '<text x="650" y="36" font-size="12" fill="#2563eb">edge RB</text>',
            '<text x="730" y="36" font-size="12" fill="#16a34a">adjacent mean</text>',
            *bars,
            "</svg>",
        ]
    )
    (output_dir / "wideband_correlations.svg").write_text(corr_svg, encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


if __name__ == "__main__":
    main()
