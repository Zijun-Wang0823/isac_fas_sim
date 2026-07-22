from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from diagnostics.qos_aware_hbf_diagnostic import (
    SOURCE,
    _load_frozen_analog_config,
    _write_json,
    run_hbf_comparison,
)
from solvers.hbf_communication_preservation import hbf_mode_config
from solvers.hbf_communication_preservation import effective_hbf_algorithm_hash
from solvers.hbf_full_covariance import is_successful_stage1_status
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash


ROOT = Path(__file__).resolve().parents[1]
M3_MODE = "fixed_direction_rank_one_communication_repair"
M4_MODE = "fixed_analog_full_covariance_sensing_first"
FAILED_IDENTITY = "compact_left|0|0|1|1"
DEFAULT_ARTIFACT_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260718_m4_analog_refinement_tier1"
    / "tier1"
)
DEFAULT_ANALOG_CONFIG = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260718_m4_analog_refinement"
    / "screening"
    / "frozen_analog_config.yaml"
)
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260719_m4_stage1_final_replays"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay one exact frozen-A2 Tier-1 interval"
    )
    parser.add_argument("--identity", required=True)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--analog-config", type=Path, default=DEFAULT_ANALOG_CONFIG)
    parser.add_argument("--source-csv", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument("--reuse-comparison", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_key, interval_index = parse_interval_identity(args.identity)
    output_dir = args.output_root / args.identity.replace("|", "_")
    comparison_dir = output_dir / "comparison"
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    analog_config = _load_frozen_analog_config(args.analog_config)
    if args.reuse_comparison:
        if not (comparison_dir / "hbf_mode_comparison_full.json").is_file():
            raise FileNotFoundError("reusable comparison artifact is missing")
    else:
        run_hbf_comparison(
            args.source_csv,
            comparison_dir,
            tier="tier1",
            modes=(M3_MODE, M4_MODE),
            config=config,
            duration=int(args.duration),
            warmup_duration=int(args.trajectory_warmup_duration),
            analog_design_config=analog_config,
            selected_case_keys={case_key},
        )
    verdict = evaluate_replay(
        identity=args.identity,
        interval_index=interval_index,
        artifact_root=args.artifact_root,
        comparison_dir=comparison_dir,
        analog_config_path=args.analog_config,
        physical_hash=config_hash(config),
        current_m4_hash=effective_hbf_algorithm_hash(
            hbf_mode_config(M4_MODE),
            system_config=config,
            realized_gap_schema_version="v2",
        ),
    )
    output_path = output_dir / "replay_verdict.json"
    _write_json(output_path, verdict)
    print(output_path)
    print(json.dumps(verdict["checks"], indent=2, sort_keys=True))
    if not verdict["all_required_checks_pass"]:
        raise RuntimeError(f"frozen-A2 replay failed: {args.identity}")


def parse_interval_identity(identity: str) -> tuple[tuple[str, int, int, int], int]:
    parts = identity.split("|")
    if len(parts) != 5:
        raise ValueError(
            "identity must be placement|offset|user|assigned_rb_count|interval"
        )
    return (
        (parts[0], int(parts[1]), int(parts[2]), int(parts[3])),
        int(parts[4]),
    )


def evaluate_replay(
    *,
    identity: str,
    interval_index: int,
    artifact_root: Path,
    comparison_dir: Path,
    analog_config_path: Path,
    physical_hash: str,
    current_m4_hash: str,
) -> dict[str, Any]:
    old_records = _read_json(artifact_root / "hbf_mode_comparison_full.json")
    new_records = _read_json(comparison_dir / "hbf_mode_comparison_full.json")
    old_record = _find_case_record(old_records, identity)
    new_record = _find_case_record(new_records, identity)
    old_m3 = old_record["modes"][M3_MODE]["intervals"][interval_index]
    old_m4 = old_record["modes"][M4_MODE]["intervals"][interval_index]
    new_m3 = new_record["modes"][M3_MODE]["intervals"][interval_index]
    new_m4 = new_record["modes"][M4_MODE]["intervals"][interval_index]
    frozen = yaml.safe_load(analog_config_path.read_text(encoding="utf-8"))
    frozen_hash = str(frozen["analog_algorithm_hash"])

    m3_sensing = _finite_float(new_m3.get("factorized_hbf_sensing_utility"))
    m4_sensing = _finite_float(new_m4.get("factorized_hbf_sensing_utility"))
    fd_sensing = _finite_float(new_m4.get("fd_upper_sensing_utility"))
    m3_reward = _finite_float(new_m3.get("fast_reward"))
    m4_reward = _finite_float(new_m4.get("fast_reward"))
    old_m4_sensing = _finite_float(old_m4.get("factorized_hbf_sensing_utility"))
    old_m4_reward = _finite_float(old_m4.get("fast_reward"))
    successful_stage2 = {"optimal", "optimal_inaccurate"}
    common_hash_keys = (
        "physical_hash",
        "geometry_hash",
        "placement_hash",
        "channel_hash",
        "schedule_hash",
        "fd_covariance_hash",
        "compact_factor_hash",
    )
    same_mode_input_hashes = all(
        new_m3.get(key) == new_m4.get(key) and bool(new_m4.get(key))
        for key in common_hash_keys
    )
    control = identity != FAILED_IDENTITY
    checks = {
        "physical_hash_match": physical_hash == str(frozen["physical_config_hash"]),
        "snapshot_identity_match": (
            new_record["case"]["snapshot_identity"]
            == old_record["case"]["snapshot_identity"]
        ),
        "m3_m4_exact_input_hashes_match": same_mode_input_hashes,
        "frozen_a2_hash_match": (
            new_m3.get("analog_algorithm_hash") == frozen_hash
            and new_m4.get("analog_algorithm_hash") == frozen_hash
        ),
        "f_rf_by_rb_hash_match_old": (
            new_m4.get("F_RF_by_rb_hash") == old_m4.get("F_RF_by_rb_hash")
        ),
        "m3_hash_unchanged": (
            new_m3.get("algorithm_hash") == hbf_mode_config(M3_MODE).normalized_hash
            and new_m3.get("algorithm_hash") == old_m3.get("algorithm_hash")
        ),
        "m4_hash_is_current_effective_hash": (
            new_m4.get("algorithm_hash") == current_m4_hash
        ),
        "m4_final_status_ok": new_m4.get("hbf_status") == "ok",
        "stage1_final_status_successful": (
            is_successful_stage1_status(
                new_m4.get("full_covariance_stage1_status")
            )
        ),
        "stage2_status_successful": (
            new_m4.get("full_covariance_stage2_status") in successful_stage2
        ),
        "factorized_gamma_one": new_m4.get("factorized_hbf_gamma_fraction") == 1.0,
        "active_user_rate_target_valid": (
            new_m4.get("active_user_rate_target_fraction") == 1.0
            and new_m4.get("active_user_rate_target_satisfied") is True
        ),
        "physical_power_valid": new_m4.get("physical_power_budget_valid") is True,
        "covariance_factor_consistency_valid": (
            new_m4.get("covariance_factor_power_consistency_valid") is True
        ),
        "m4_sensing_at_least_m3": _not_materially_less(m4_sensing, m3_sensing),
        "m4_sensing_within_fd_upper": _not_materially_greater(
            m4_sensing, fd_sensing
        ),
        "finite_reward": m4_reward is not None,
        "m4_reward_at_least_m3": _not_materially_less(m4_reward, m3_reward),
        "exact_reward_reconciliation": (
            _finite_float(new_m4.get("fast_reward_reconciliation_error")) == 0.0
        ),
        "control_sensing_no_material_regression": (
            True
            if not control
            else _not_materially_less(m4_sensing, old_m4_sensing)
        ),
        "control_reward_no_material_regression": (
            True
            if not control
            else _not_materially_less(m4_reward, old_m4_reward)
        ),
    }
    return {
        "schema_version": "frozen_a2_exact_interval_replay_v1",
        "identity": identity,
        "control_replay": control,
        "artifact_root": str(artifact_root),
        "comparison_dir": str(comparison_dir),
        "hashes": {
            key: new_m4.get(key)
            for key in (
                *common_hash_keys,
                "F_RF_by_rb_hash",
                "analog_algorithm_hash",
                "algorithm_hash",
            )
        },
        "old_m4_hash": old_m4.get("algorithm_hash"),
        "new_m4_hash": new_m4.get("algorithm_hash"),
        "m4_hash_change_documented_as_stage1_numeric_config": (
            old_m4.get("algorithm_hash") != new_m4.get("algorithm_hash")
        ),
        "snapshot_pickle_hash_provenance": {
            "old": old_record["current_snapshot_pickle_hash"],
            "new": new_record["current_snapshot_pickle_hash"],
            "match": (
                new_record["current_snapshot_pickle_hash"]
                == old_record["current_snapshot_pickle_hash"]
            ),
            "scientific_gate": False,
            "reason": (
                "snapshot pickle contains runtime metadata; snapshot_identity and "
                "semantic physical/input hashes are scientific replay gates"
            ),
        },
        "solver_path": {
            "stage1_certificate_bypass": new_m4.get(
                "stage1_certificate_bypass"
            ),
            "stage1_selected_solver": new_m4.get("stage1_selected_solver"),
            "stage1_fallback_used": new_m4.get("stage1_fallback_used"),
            "selected_stage2_solver": new_m4.get("selected_stage2_solver"),
            "stage2_fallback_used": new_m4.get("fallback_used"),
        },
        "metrics": {
            "m3_sensing": m3_sensing,
            "m4_sensing": m4_sensing,
            "fd_sensing": fd_sensing,
            "m4_over_fd_sensing": (
                None
                if m4_sensing is None or fd_sensing in {None, 0.0}
                else m4_sensing / fd_sensing
            ),
            "m3_reward": m3_reward,
            "m4_reward": m4_reward,
            "old_m4_sensing": old_m4_sensing,
            "old_m4_reward": old_m4_reward,
        },
        "checks": checks,
        "all_required_checks_pass": bool(all(checks.values())),
    }


def _find_case_record(records: list[dict[str, Any]], identity: str) -> dict[str, Any]:
    case_key, _ = parse_interval_identity(identity)
    matches = [
        record
        for record in records
        if (
            record["case"]["placement_mode"],
            int(record["case"]["trajectory_offset"]),
            int(record["case"]["user_index"]),
            int(record["case"]["assigned_rb_count"]),
        )
        == case_key
    ]
    if len(matches) != 1:
        raise ValueError(f"identity matched {len(matches)} case records: {identity}")
    return matches[0]


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _not_materially_less(value: float | None, reference: float | None) -> bool:
    if value is None or reference is None:
        return False
    tolerance = max(1.0e-8, 1.0e-6 * max(abs(reference), 1.0))
    return bool(value + tolerance >= reference)


def _not_materially_greater(value: float | None, reference: float | None) -> bool:
    if value is None or reference is None:
        return False
    tolerance = max(1.0e-8, 1.0e-6 * max(abs(reference), 1.0))
    return bool(value <= reference + tolerance)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
