from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
from typing import Any

import numpy as np
import yaml

from core.config import load_config
from core.sensing_objective import NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
from core.types import SystemConfig
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import (
    HeuristicCSIAwareScheduler,
    QueueAwareOrthogonalJointScheduler,
    default_heuristic_scheduler,
)
from policies.structured_top_policy import StructuredLayer1Policy
from policies.top_state_encoder import top_observation_normalization_schema
from solvers.hbf_communication_preservation import (
    HBFCommunicationPreservationConfig,
)
from train.train_full_model import sample_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1_CONFIG = ROOT / "configs" / "nearfield_wideband_training_32rf.yaml"
STAGE_NAME = "layer1_with_frozen_heuristic_layer2"


def load_stage1_config(path: Path | str = DEFAULT_STAGE1_CONFIG, *, seed: int = 101) -> SystemConfig:
    raw = dataclasses.asdict(load_config(path))
    raw["random_seed"] = int(seed)
    config = SystemConfig.from_dict(raw)
    assert_fixed_stage1_config(config)
    return config


def assert_fixed_stage1_config(config: SystemConfig) -> None:
    exact = {
        "carrier_frequency": 28.0e9,
        "total_bandwidth": 2.4e9,
        "num_rb": 24,
        "num_users": 10,
        "num_objects": 6,
        "num_fa": 128,
        "num_candidate_ports": 96,
        "num_active_ports_per_fa": 8,
        "num_active_ports": 1024,
        "num_rf_chains": 32,
        "hbf_architecture": "grouped_ttd",
        "hbf_fas_per_cluster": 4,
        "hbf_rf_chains_per_cluster": 1,
        "hbf_num_rf_chains": 32,
        "hbf_ttd_enabled": True,
        "hbf_elements_per_ttd": 2,
        "scientific_gamma_min": 0.1,
        "fd_backend": "large_array_reduced_sdp",
        "reduced_fd_max_dimension": 24,
        "reduced_fd_solver": "CLARABEL",
        "reduced_fd_allow_power_lp_fallback": False,
        "switching_service_mode": "partial_service_survivors",
        "switching_phase_scheduler_mode": "current_layer2_policy",
        "switching_phase_reoptimize_fd": True,
        "switching_phase_use_survivor_array": True,
        "max_moved_fas_per_epoch": 32,
        "max_moved_active_ports_per_fa": 4,
    }
    failures = {
        name: (getattr(config, name), expected)
        for name, expected in exact.items()
        if getattr(config, name) != expected
    }
    vector_checks = {
        "scientific_rate_min": np.all(config.scientific_rate_min == 10_000_000.0),
        "traffic_arrival_lambda": np.all(config.traffic_arrival_lambda == 600.0),
        "movement_speed": np.all(config.movement_speed == 10.0),
        "movement_power": np.all(config.movement_power == 0.001),
    }
    failures.update(
        {name: (False, True) for name, passed in vector_checks.items() if not passed}
    )
    if config.packet_size_bits != 12_000.0:
        failures["packet_size_bits"] = (config.packet_size_bits, 12_000.0)
    if config.queue_max_bits != 10_000_000.0:
        failures["queue_max_bits"] = (config.queue_max_bits, 10_000_000.0)
    if tuple(config.top_duration_choices) != (2, 4, 8, 16, 32, 64, 128):
        failures["top_duration_choices"] = (config.top_duration_choices, (2, 4, 8, 16, 32, 64, 128))
    if tuple(config.top_move_deltas) != (-8, -4, -2, -1, 1, 2, 4, 8):
        failures["top_move_deltas"] = (config.top_move_deltas, (-8, -4, -2, -1, 1, 2, 4, 8))
    if failures:
        raise ValueError(f"Stage-1 fixed scientific config mismatch: {failures}")


def config_hash(config: SystemConfig) -> str:
    normalized = dataclasses.asdict(config)
    for name in (
        "sensing_objective_mode",
        "sensing_min_weight",
        "sensing_mean_weight",
        "sensing_reference_epsilon",
        "sensing_require_all_objects",
        "sensing_fixed_reference_geometry",
        "sensing_fixed_reference_analog_mode",
        "sensing_fixed_reference_epsilon",
        "sensing_absolute_min_weight",
        "sensing_absolute_mean_weight",
        "sensing_absolute_secondary_cap",
        "sensing_relative_fairness_ratio",
        "sensing_absolute_floor_enabled",
        "sensing_absolute_floor",
        "sensing_absolute_floor_lock_tolerance",
        "sensing_absolute_floor_penalty_weight",
    ):
        normalized.pop(name, None)
    if config.port_position_mode == "discrete":
        normalized.pop("port_position_mode", None)
        normalized.pop("minimum_port_spacing_wavelengths", None)
    payload = json.dumps(_jsonable(normalized), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hardware_signature(config: SystemConfig) -> dict[str, Any]:
    return {
        "num_fa": config.num_fa,
        "active_elements_per_fa": config.num_active_ports_per_fa,
        "active_elements": config.num_active_ports,
        "num_rf_chains": config.num_rf_chains,
        "architecture": config.hbf_architecture,
        "fas_per_cluster": config.hbf_fas_per_cluster,
        "rf_chains_per_cluster": config.hbf_rf_chains_per_cluster,
        "elements_per_ttd": config.hbf_elements_per_ttd,
        "ttd_enabled": config.hbf_ttd_enabled,
        "ttd_grouping": config.hbf_ttd_grouping,
        "group_assignment": config.hbf_group_to_rf_assignment,
    }


def make_stage1_scenario(config: SystemConfig, seed: int) -> dict[str, Any]:
    return sample_scenario(
        config,
        np.random.default_rng(int(seed)),
        scatterers_per_link=max(config.comm_paths_per_link - 1, 0),
        initial_queue_load_max=0.20,
        user_speed_mps=config.user_speed_max_mps,
        target_speed_mps=config.target_speed_max_mps,
    )


def make_stage1_env(
    config: SystemConfig,
    scenario: dict[str, Any],
    *,
    hbf_mode: str | HBFCommunicationPreservationConfig,
    scheduler: HeuristicCSIAwareScheduler | QueueAwareOrthogonalJointScheduler | None = None,
) -> ProtocolEnv:
    heuristic = default_heuristic_scheduler(config) if scheduler is None else scheduler
    allowed = (HeuristicCSIAwareScheduler, QueueAwareOrthogonalJointScheduler)
    if type(heuristic) not in allowed:
        raise TypeError("Stage 1 requires a supported deterministic heuristic scheduler")
    has_scene = scenario.get("scene_scatterer_positions") is not None
    hbf_kwargs = (
        {"hbf_preservation_config": hbf_mode}
        if isinstance(hbf_mode, HBFCommunicationPreservationConfig)
        else {"hbf_algorithm_mode": str(hbf_mode)}
    )
    env = ProtocolEnv(
        config=config,
        user_positions=scenario["user_positions"],
        object_positions=scenario["object_positions"],
        user_velocities=scenario.get("user_velocities"),
        object_velocities=scenario.get("object_velocities"),
        scatterer_positions_comm=None if has_scene else scenario.get("scatterer_positions_comm"),
        scatterer_positions_sensing=None if has_scene else scenario.get("scatterer_positions_sensing"),
        scene_scatterer_positions=scenario.get("scene_scatterer_positions"),
        scene_scatterer_coefficients=scenario.get("scene_scatterer_coefficients"),
        comm_scatterer_indices=scenario.get("comm_scatterer_indices"),
        sensing_scatterer_indices=scenario.get("sensing_scatterer_indices"),
        channel_seed=scenario.get("channel_seed"),
        gamma_min=config.scientific_gamma_min,
        rate_min=config.scientific_rate_min,
        fd_backend=config.fd_backend,
        scheduler=heuristic,
        use_hbf=True,
        **hbf_kwargs,
    )
    env.queue_lengths = np.asarray(
        scenario.get("initial_queue_bits", config.initial_queue_bits), dtype=float
    ).copy()
    if (
        config.sensing_objective_mode
        == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
        and (not env.use_hbf or not env.hbf_execution_required)
    ):
        raise RuntimeError(
            "normalized sensing reward requires realized factorized-HBF sensing metrics"
        )
    if not env.use_hbf:
        raise RuntimeError("HBF must be enabled in every Stage-1 environment")
    return env


def heuristic_layer2_checksum(scheduler: Any, config: SystemConfig) -> str:
    allowed = (HeuristicCSIAwareScheduler, QueueAwareOrthogonalJointScheduler)
    if type(scheduler) not in allowed:
        raise TypeError("unexpected Stage-1 Layer-2 implementation")
    if hasattr(scheduler, "identity_payload"):
        scheduler_state = scheduler.identity_payload()
        source = inspect.getsource(type(scheduler))
    else:
        scheduler_state = {
            key: value
            for key, value in scheduler.__dict__.items()
            if key != "config"
        }
        source = inspect.getsource(HeuristicCSIAwareScheduler)
    payload = {
        "class": f"{type(scheduler).__module__}.{type(scheduler).__qualname__}",
        "source": source,
        "state": scheduler_state,
        "config_hash": config_hash(config),
    }
    return hashlib.sha256(
        json.dumps(_jsonable(payload), sort_keys=True).encode("utf-8")
    ).hexdigest()


def rollout_scientific_audit(env: ProtocolEnv) -> dict[str, Any]:
    records = env.last_fast_records
    fd_status_pass = bool(records) and all(
        str(record["fd_status"]).lower() in set(env.config.accepted_fd_statuses)
        for record in records
    )
    hbf_status_pass = bool(records) and all(
        record["realized_gap"] is not None
        and record["realized_gap"].hbf_result.status == "ok"
        for record in records
    )
    power_pass = bool(records) and all(
        record["realized_gap"] is not None
        and record["realized_gap"].hbf_power_match_pass
        for record in records
    )
    backend_pass = bool(records) and all(
        record["fast_metric"].backend == "HBF"
        and record["fast_reward_breakdown"]["qos_residual_backend"] == "HBF"
        for record in records
    )
    normalized_sensing_hbf_authority_pass = bool(records) and all(
        (
            env.config.sensing_objective_mode
            != NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
        )
        or (
            record["fast_metric"].backend == "HBF"
            and record["realized_gap"] is not None
            and (record["realized_gap"].hbf_result.audit or {}).get(
                "sensing_reward_authority"
            )
            == "realized_factorized_hbf"
            and np.isclose(
                record["fast_metric"].sensing_score,
                float(
                    (record["realized_gap"].hbf_result.audit or {}).get(
                        "sensing_utility_hbf", np.nan
                    )
                ),
                rtol=1.0e-12,
                atol=1.0e-12,
            )
        )
        for record in records
    )
    queue_pass = bool(env.last_queue_ledgers) and all(
        ledger.conservation_pass for ledger in env.last_queue_ledgers
    )
    finite = all(
        np.isfinite(record["fast_reward"])
        and np.all(np.isfinite(record["fast_metric"].rate_per_user))
        and np.isfinite(record["fast_metric"].sensing_score)
        for record in records
    )
    no_gap = all(
        not row["layer1_gap_visible"]
        and not row["current_realized_gap_in_current_observation"]
        for row in env.last_layer2_gap_audit
    )
    valid = all(
        (
            fd_status_pass,
            hbf_status_pass,
            power_pass,
            backend_pass,
            normalized_sensing_hbf_authority_pass,
            queue_pass,
            finite,
            no_gap,
        )
    )
    return {
        "fd_status_pass": fd_status_pass,
        "hbf_status_pass": hbf_status_pass,
        "hbf_power_match_pass": power_pass,
        "backend_dataflow_pass": backend_pass,
        "normalized_sensing_hbf_reward_authority_pass": (
            normalized_sensing_hbf_authority_pass
        ),
        "queue_conservation_pass": queue_pass,
        "finite_metrics": finite,
        "layer1_no_gap_pass": no_gap,
        "scientifically_valid": valid,
        "max_hbf_power_match_error": max(
            (record["realized_gap"].hbf_power_match_error for record in records),
            default=np.inf,
        ),
    }


def write_run_config_artifacts(
    run_dir: Path, config_path: Path, config: SystemConfig
) -> None:
    resolved = _jsonable(dataclasses.asdict(config))
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "config_hash.txt").write_text(config_hash(config) + "\n", encoding="utf-8")
    (run_dir / "config_source.txt").write_text(str(config_path.resolve()) + "\n", encoding="utf-8")


def save_stage1_checkpoint(
    directory: Path,
    policy: StructuredLayer1Policy,
    config: SystemConfig,
    config_path: Path,
    rng: np.random.Generator,
    *,
    seed: int,
    update_count: int,
    best_validation_score: float,
    scheduler_checksum: str,
    training_state: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"layer1_update_{update_count:05d}.npz"
    metadata_path = directory / f"layer1_update_{update_count:05d}.json"
    state_path = directory / f"layer1_update_{update_count:05d}.state.pkl"
    temporary_model = directory / f".{model_path.stem}.tmp.npz"
    policy.save(temporary_model)
    _fsync_file(temporary_model)
    os.replace(temporary_model, model_path)
    if training_state is not None:
        _atomic_write_pickle(state_path, training_state)
    metadata = {
        "stage": STAGE_NAME,
        "config_path": str(config_path.resolve()),
        "config_hash": config_hash(config),
        "resolved_system_config": _jsonable(dataclasses.asdict(config)),
        "hardware_signature": hardware_signature(config),
        "observation_schema_version": "layer1_setwise_physical_v1",
        "normalization_schema": top_observation_normalization_schema(config),
        "structured_action_schema": policy.action_schema(),
        "duration_choices": list(config.top_duration_choices),
        "move_deltas": list(config.top_move_deltas),
        "max_moved_fas": config.max_moved_fas_per_epoch,
        "max_moved_slots_per_fa": config.max_moved_active_ports_per_fa,
        "seed": int(seed),
        "update_count": int(update_count),
        "optimizer_state": {"type": "sgd", "step": int(update_count)},
        "rng_state": _jsonable(rng.bit_generator.state),
        "best_validation_score": float(best_validation_score),
        "heuristic_layer2_identity_hash": scheduler_checksum,
        "git_diff_hash": git_diff_hash(),
        "policy_checksum": policy.checksum(),
    }
    if training_state is not None:
        hbf_runtime = dict(training_state.get("hbf_runtime_metadata", {}))
        metadata.update(
            {
                "resume_schema_version": "stage1_exact_resume_v1",
                "training_state_file": state_path.name,
                "training_state_sha256": _file_sha256(state_path),
                "episode_index": int(training_state["next_episode_index"]),
                "slow_step_index": int(training_state["next_slow_step_index"]),
                "exploration_schedule_position": int(
                    training_state["exploration_schedule_position"]
                ),
                "entropy_schedule_position": int(
                    training_state["entropy_schedule_position"]
                ),
                "validation_schedule_position": int(
                    training_state["validation_schedule_position"]
                ),
                "hbf_runtime_metadata": hbf_runtime,
                "canonical_hbf_algorithm_mode": hbf_runtime.get(
                    "canonical_hbf_algorithm_mode", ""
                ),
                "effective_hbf_algorithm_hash": hbf_runtime.get(
                    "effective_hbf_algorithm_hash", ""
                ),
                "hbf_mode_source": hbf_runtime.get("hbf_mode_source", ""),
                "realized_gap_schema_version": hbf_runtime.get(
                    "realized_gap_schema_version", ""
                ),
            }
        )
    _atomic_write_text(metadata_path, json.dumps(metadata, indent=2))
    return model_path, metadata_path


def load_stage1_checkpoint(
    model_path: Path,
    metadata_path: Path,
    policy: StructuredLayer1Policy,
    config: SystemConfig,
    scheduler_checksum: str,
) -> dict[str, Any]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "stage": STAGE_NAME,
        "config_hash": config_hash(config),
        "heuristic_layer2_identity_hash": scheduler_checksum,
        "hardware_signature": hardware_signature(config),
        "normalization_schema": top_observation_normalization_schema(config),
        "structured_action_schema": policy.action_schema(),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"incompatible Stage-1 checkpoint: {mismatches}")
    policy.load(model_path)
    if policy.checksum() != metadata["policy_checksum"]:
        raise ValueError("Stage-1 checkpoint policy checksum mismatch")
    return metadata


def load_stage1_resume_checkpoint(
    model_path: Path,
    metadata_path: Path,
    policy: StructuredLayer1Policy,
    config: SystemConfig,
    scheduler_checksum: str,
    *,
    state_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    metadata = load_stage1_checkpoint(
        model_path, metadata_path, policy, config, scheduler_checksum
    )
    if metadata.get("resume_schema_version") != "stage1_exact_resume_v1":
        raise ValueError("Stage-1 checkpoint does not contain exact resume state")
    resolved_state_path = (
        metadata_path.parent / metadata["training_state_file"]
        if state_path is None
        else Path(state_path)
    )
    if not resolved_state_path.is_file():
        raise ValueError(f"Stage-1 resume state is missing: {resolved_state_path}")
    actual_hash = _file_sha256(resolved_state_path)
    if actual_hash != metadata.get("training_state_sha256"):
        raise ValueError("Stage-1 resume-state checksum mismatch")
    with resolved_state_path.open("rb") as handle:
        training_state = pickle.load(handle)
    update_count = int(metadata["update_count"])
    required_equal = {
        "global_update_count": update_count,
        "exploration_schedule_position": update_count,
        "entropy_schedule_position": update_count,
    }
    mismatches = {
        key: (training_state.get(key), expected)
        for key, expected in required_equal.items()
        if training_state.get(key) != expected
    }
    if metadata.get("optimizer_state") != {"type": "sgd", "step": update_count}:
        mismatches["optimizer_state"] = (
            metadata.get("optimizer_state"),
            {"type": "sgd", "step": update_count},
        )
    if training_state.get("rng_state") != metadata.get("rng_state"):
        mismatches["rng_state"] = ("sidecar", "metadata")
    if mismatches:
        raise ValueError(f"incompatible Stage-1 resume state: {mismatches}")
    return metadata, training_state, resolved_state_path


def git_diff_hash() -> str:
    result = subprocess.run(
        ["git", "diff", "--no-ext-diff"], cwd=ROOT, capture_output=True, check=False
    )
    return hashlib.sha256(result.stdout).hexdigest()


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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_pickle(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())
