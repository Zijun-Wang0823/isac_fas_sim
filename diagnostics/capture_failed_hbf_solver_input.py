from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from core.continuous_ports import continuous_positions_to_coordinates
from core.types import ContinuousPlacementTopAction
from diagnostics.broader_no_update_placement_audit import (
    CONFIG_PATH,
    M4_MODE,
    placement_catalog,
)
from diagnostics.replay_failed_hbf_intervals import (
    file_sha256,
    find_source_interval,
    interval_identity,
    interval_identity_payload,
    write_json,
)
from envs.protocol_env import _stable_array_hash
from solvers.hbf_hardware import build_available_array_view
import solvers.hbf_full_covariance as full_covariance_module
from train.continuous_stage1_common import (
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)


class ExactSolverInputCaptured(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture exact pre-HBF solver input")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interval-identity", required=True)
    parser.add_argument("--snapshot-from", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    capture_solver_input(
        args.run_dir.resolve(),
        str(args.interval_identity),
        args.snapshot_from.resolve(),
        args.output_dir.resolve(),
    )


def capture_solver_input(
    run_dir: Path,
    requested_identity: str,
    snapshot_from: Path,
    output_dir: Path,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite solver-input capture: {output_dir}")
    output_dir.mkdir(parents=True)
    source_record, source_interval = find_source_interval(
        run_dir / "progress_top_actions.jsonl", requested_identity
    )
    source_top = source_record["top_action"]
    baseline_manifest_path = snapshot_from.parent / "replay_manifest.json"
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    if baseline_manifest["saved_predecision_snapshot_sha256"] != file_sha256(
        snapshot_from
    ):
        raise RuntimeError("baseline snapshot SHA-256 differs from its manifest")
    config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=M4_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="full_aperture_uniform",
        stale_warmup_steps=0,
    )
    snapshot = pickle.loads(snapshot_from.read_bytes())
    env.restore_full_snapshot(snapshot)
    catalog, _ = placement_catalog(config)
    placement = str(source_top["placement_name"])
    offset = int(source_top["offset"])
    target_fast_index = int(source_interval["fast_interval_index"])
    env.current_positions_meters = catalog[placement].copy()
    env.continuous_initialization_metadata = {
        "mode": "exact_solver_input_capture",
        "source_placement_mode": placement,
        "trajectory_offset_warmup_steps": offset,
        "warmup_duration_fast_intervals": 2,
        "scenario_seed": 20202,
    }
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=2,
    )
    captured: dict[str, Any] = {}

    def capture(context: dict[str, Any]) -> None:
        if int(context["fast_interval_index"]) != target_fast_index:
            return
        payload = interval_identity_payload(
            placement_mode=placement,
            trajectory_offset=offset,
            episode_index=int(source_interval["episode_index"]),
            slow_step_index=int(source_interval["slow_step_index"]),
            global_step=int(source_interval["global_step"]),
            fast_interval_index=target_fast_index,
            physical_state_hash=str(context["physical_state_hash"]),
        )
        hashes = {
            "interval_identity": interval_identity(payload),
            "physical_state_hash": str(context["physical_state_hash"]),
            "placement_hash": str(context["placement_hash"]),
            "channel_hash": _stable_array_hash(
                context["channel"].h, context["channel"].a
            ),
            "schedule_hash": _stable_array_hash(
                context["schedule"].M_c.astype(np.int8),
                context["schedule"].M_s.astype(np.int8),
            ),
        }
        expected = {
            key: source_interval[key]
            for key in hashes
        }
        if hashes != expected:
            raise RuntimeError(f"captured pre-HBF hashes differ: {hashes} != {expected}")
        coordinates = continuous_positions_to_coordinates(
            env.current_positions_meters, config
        )
        view = build_available_array_view(
            config,
            continuous_positions_meters=env.current_positions_meters,
            coordinates=coordinates,
        )
        captured.update(
            {
                "schema_version": "exact_failed_hbf_solver_input_v1",
                "requested_interval_identity": requested_identity,
                "identity_payload": payload,
                "hashes_asserted_before_hbf": hashes,
                "source_interval": copy.deepcopy(source_interval),
                "source_top_action": copy.deepcopy(source_top),
                "channel": copy.deepcopy(context["channel"]),
                "fd_result": copy.deepcopy(context["fd_result"]),
                "schedule": copy.deepcopy(context["schedule"]),
                "config": copy.deepcopy(config),
                "available_array_view": copy.deepcopy(view),
                "hbf_preservation_config": copy.deepcopy(
                    env.hbf_preservation_config
                ),
                "qos_target_bps": env.frozen_qos_target_bps.copy(),
                "gamma_min": copy.deepcopy(env.gamma_min),
                "sensing_weights": np.ones(
                    (config.num_objects, config.num_rb), dtype=float
                ),
                "current_positions_meters": env.current_positions_meters.copy(),
            }
        )
        raise ExactSolverInputCaptured(requested_identity)

    env._diagnostic_pre_hbf_hook = capture
    previous_profile = full_covariance_module.STAGE2_NUMERICAL_PROFILE_OVERRIDE
    full_covariance_module.STAGE2_NUMERICAL_PROFILE_OVERRIDE = "legacy_v1"
    try:
        env.step_top(stay)
    except ExactSolverInputCaptured:
        pass
    finally:
        full_covariance_module.STAGE2_NUMERICAL_PROFILE_OVERRIDE = previous_profile
    if not captured:
        raise RuntimeError("target solver input was not captured")
    input_path = output_dir / "exact_solver_input.pkl"
    input_path.write_bytes(pickle.dumps(captured, protocol=5))
    write_json(
        output_dir / "solver_input_manifest.json",
        {
            "schema_version": "exact_failed_hbf_solver_input_manifest_v1",
            "requested_interval_identity": requested_identity,
            "source_run_dir": str(run_dir),
            "source_baseline_manifest": str(baseline_manifest_path),
            "source_snapshot": str(snapshot_from),
            "source_snapshot_sha256": file_sha256(snapshot_from),
            "exact_solver_input": str(input_path),
            "exact_solver_input_sha256": file_sha256(input_path),
            "hashes_asserted_before_hbf": captured["hashes_asserted_before_hbf"],
            "historical_prefix_profile": "legacy_v1",
            "policy_updates": 0,
        },
    )
    print(json.dumps(captured["hashes_asserted_before_hbf"], indent=2), flush=True)


if __name__ == "__main__":
    main()
