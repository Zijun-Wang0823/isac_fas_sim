from __future__ import annotations

from dataclasses import fields, is_dataclass
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from core.continuous_ports import continuous_positions_to_coordinates
from solvers.hbf_hardware import (
    HBFAnalogParameters,
    build_available_array_view,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs" / "layer1_continuous_16rf"
FORBIDDEN_ARTIFACT_MARKERS = (
    "checkpoint_005",
    "terminal_solver_failure_update5",
    "transition_packages",
)
CHECKPOINT_GLOB = "**/checkpoint_00[1-4]/*.state.pkl"
FAILURE_PACKAGE_GLOB = "**/failed_transitions/**/full_replay_package.pkl"
EXACT_INPUT_GLOB = "**/solver_inputs/**/exact_solver_input.pkl"


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _update_hash(digest: Any, value: Any) -> None:
    if value is None:
        digest.update(b"N")
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"A")
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.view(np.uint8))
        return
    if isinstance(value, np.generic):
        _update_hash(digest, value.item())
        return
    if isinstance(value, (str, bytes, bool, int, float, complex)):
        digest.update(type(value).__name__.encode("ascii"))
        digest.update(repr(value).encode("utf-8"))
        return
    if isinstance(value, slice):
        digest.update(b"slice")
        _update_hash(digest, (value.start, value.stop, value.step))
        return
    if is_dataclass(value):
        digest.update(type(value).__qualname__.encode("utf-8"))
        for field in fields(value):
            digest.update(field.name.encode("utf-8"))
            _update_hash(digest, getattr(value, field.name))
        return
    if isinstance(value, dict):
        digest.update(b"D")
        for key in sorted(value, key=lambda item: repr(item)):
            _update_hash(digest, key)
            _update_hash(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(type(value).__name__.encode("ascii"))
        for item in value:
            _update_hash(digest, item)
        return
    if hasattr(value, "__dict__"):
        digest.update(type(value).__qualname__.encode("utf-8"))
        _update_hash(digest, vars(value))
        return
    digest.update(type(value).__qualname__.encode("utf-8"))
    digest.update(repr(value).encode("utf-8"))


def value_hash(*values: Any) -> str:
    digest = hashlib.sha256()
    for value in values:
        _update_hash(digest, value)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _load_pickle(path: Path) -> dict[str, Any]:
    payload = pickle.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise TypeError(f"expected dictionary pickle: {path}")
    return payload


def _is_forbidden(path: Path) -> bool:
    normalized = path.as_posix().lower()
    return any(marker in normalized for marker in FORBIDDEN_ARTIFACT_MARKERS)


def _resolve_fixed_reference(
    snapshot: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    stored = record.get("fixed_sensing_reference")
    if stored is not None and hasattr(stored, "reference_hash"):
        return stored
    audit = dict(record["realized_gap"].hbf_result.audit or {})
    reference_hash = (
        stored.get("sensing_fixed_reference_hash")
        if isinstance(stored, dict)
        else None
    ) or audit.get("sensing_fixed_reference_hash")
    if reference_hash is None:
        raise KeyError("saved record has no fixed sensing-reference hash")
    for value in snapshot["fixed_sensing_reference_cache"].values():
        if getattr(value, "reference_hash", None) == reference_hash:
            return value
    raise KeyError(f"fixed sensing reference is absent from cache: {reference_hash}")


def _record_case_data(
    payload: dict[str, Any],
    *,
    snapshot_key: str,
    record_container: str,
    records_key: str,
    record_index: int,
) -> dict[str, Any]:
    snapshot = payload[snapshot_key]
    records = payload[records_key] if record_container == "payload" else snapshot[records_key]
    record = records[int(record_index)]
    config = snapshot["scheduler_state"]["config"]
    positions = np.asarray(snapshot["current_positions_meters"], dtype=float)
    stored_hbf = record["realized_gap"].hbf_result
    fixed_parameters = HBFAnalogParameters(
        np.asarray(stored_hbf.phase_rad, dtype=float).copy(),
        np.asarray(stored_hbf.delay_s, dtype=float).copy(),
        np.asarray(stored_hbf.group_to_rf, dtype=np.int64).copy(),
    )
    fixed_reference = _resolve_fixed_reference(snapshot, record)
    view = build_available_array_view(
        config,
        continuous_positions_meters=positions,
        coordinates=continuous_positions_to_coordinates(positions, config),
    )
    return {
        "kind": "record",
        "snapshot": snapshot,
        "record": record,
        "channel": record["channel"],
        "fd_result": record["fd_result"],
        "schedule": record["schedule"],
        "config": config,
        "available_array_view": view,
        "hbf_preservation_config": snapshot["hbf_preservation_config"],
        "qos_target_bps": np.asarray(
            snapshot["frozen_qos_target_bps"], dtype=float
        ),
        "gamma_min": float(snapshot["gamma_min"]),
        "sensing_weights": np.ones(
            (config.num_objects, config.num_rb), dtype=float
        ),
        "fixed_analog_parameters": fixed_parameters,
        "fixed_sensing_reference": fixed_reference,
        "queue_lengths": np.asarray(
            record.get("queue_after", record["queue_ledger"].queue_after),
            dtype=float,
        ),
        "qos_epsilon_bps": float(snapshot["qos_config"].epsilon_bps),
        "source_fast_reward": float(record["fast_reward"]),
        "stored_hbf": stored_hbf,
    }


def load_case(entry: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / entry["source_path"]
    payload = _load_pickle(path)
    if entry["kind"] == "exact_solver_input":
        source_interval = payload.get("source_interval", {})
        return {
            "kind": "exact_solver_input",
            "channel": payload["channel"],
            "fd_result": payload["fd_result"],
            "schedule": payload["schedule"],
            "config": payload["config"],
            "available_array_view": payload["available_array_view"],
            "hbf_preservation_config": payload["hbf_preservation_config"],
            "qos_target_bps": np.asarray(payload["qos_target_bps"], dtype=float),
            "gamma_min": float(payload["gamma_min"]),
            "sensing_weights": np.asarray(
                payload["sensing_weights"], dtype=float
            ),
            "fixed_analog_parameters": None,
            "fixed_sensing_reference": None,
            "queue_lengths": None,
            "qos_epsilon_bps": None,
            "source_fast_reward": source_interval.get("fast_reward"),
            "stored_hbf": None,
        }
    return _record_case_data(
        payload,
        snapshot_key=entry["snapshot_key"],
        record_container=entry["record_container"],
        records_key=entry["records_key"],
        record_index=int(entry["record_index"]),
    )


def _case_hashes(
    case: dict[str, Any],
    *,
    state_hash: str,
    action_hash: str | None,
    placement_hash: str | None,
    physical_state_hash: str | None,
) -> dict[str, Any]:
    channel = case["channel"]
    schedule = case["schedule"]
    channel_hash = value_hash(channel.h, channel.a)
    schedule_hash = value_hash(
        np.asarray(schedule.M_c, dtype=np.int8),
        np.asarray(schedule.M_s, dtype=np.int8),
    )
    solver_input_hash = value_hash(
        channel,
        case["fd_result"],
        schedule,
        case["config"],
        case["available_array_view"],
        case["hbf_preservation_config"],
        case["qos_target_bps"],
        case["gamma_min"],
        case["sensing_weights"],
        case["fixed_analog_parameters"],
        case["fixed_sensing_reference"],
    )
    deduplication_hash = value_hash(
        state_hash,
        action_hash,
        placement_hash,
        physical_state_hash,
        channel_hash,
        schedule_hash,
        solver_input_hash,
    )
    return {
        "checkpoint_or_state_hash": state_hash,
        "action_hash": action_hash,
        "placement_hash": placement_hash,
        "physical_state_hash": physical_state_hash,
        "channel_hash": channel_hash,
        "schedule_hash": schedule_hash,
        "solver_input_hash": solver_input_hash,
        "deduplication_hash": deduplication_hash,
    }


def _record_candidate(
    path: Path,
    *,
    payload: dict[str, Any],
    snapshot_key: str,
    record_container: str,
    records_key: str,
    record_index: int,
    role: str,
    coverage: list[str],
    priority: int,
) -> dict[str, Any]:
    locator = {
        "kind": "record",
        "source_path": _relative(path),
        "snapshot_key": snapshot_key,
        "record_container": record_container,
        "records_key": records_key,
        "record_index": int(record_index),
    }
    case = load_case(locator)
    record = case["record"]
    state_hash = file_sha256(path)
    action_hash = None
    if "sampled_stay" in payload:
        action_hash = value_hash(
            payload.get("sampled_stay"),
            payload.get("sampled_duration"),
            payload.get("position_action"),
            payload.get("projected_physical_placement"),
        )
    hashes = _case_hashes(
        case,
        state_hash=state_hash,
        action_hash=action_hash,
        placement_hash=record.get("placement_hash"),
        physical_state_hash=record.get("physical_state_hash"),
    )
    audit = dict(case["stored_hbf"].audit or {})
    return {
        **locator,
        "role": role,
        "coverage": coverage,
        "priority": int(priority),
        "source_file_sha256": state_hash,
        "source_hbf_status": case["stored_hbf"].status,
        "source_stage2_status": audit.get("full_covariance_stage2_status"),
        "source_failure_reason": audit.get("failure_reason"),
        "source_fast_reward": case["source_fast_reward"],
        "source_sensing_utility": audit.get("sensing_utility_hbf"),
        **hashes,
    }


def _exact_candidate(
    path: Path,
    *,
    role: str,
    coverage: list[str],
    priority: int,
) -> dict[str, Any]:
    locator = {
        "kind": "exact_solver_input",
        "source_path": _relative(path),
    }
    payload = _load_pickle(path)
    case = load_case(locator)
    source_interval = payload.get("source_interval", {})
    state_hash = file_sha256(path)
    hashes = _case_hashes(
        case,
        state_hash=state_hash,
        action_hash=value_hash(payload.get("source_top_action")),
        placement_hash=source_interval.get("placement_hash"),
        physical_state_hash=source_interval.get("physical_state_hash"),
    )
    return {
        **locator,
        "role": role,
        "coverage": coverage,
        "priority": int(priority),
        "source_file_sha256": state_hash,
        "source_hbf_status": source_interval.get("solver_status"),
        "source_stage2_status": source_interval.get(
            "full_covariance_stage2_status"
        ),
        "source_failure_reason": source_interval.get("fast_interval_failures"),
        "source_fast_reward": source_interval.get("fast_reward"),
        "source_sensing_utility": source_interval.get("sensing_utility_hbf"),
        **hashes,
    }


def build_corpus_manifest() -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []

    special_package = (
        RUN_ROOT
        / "20260723_soft_fairness_updates_005_006_retry03"
        / "failed_transitions"
        / "failure_000"
        / "full_replay_package.pkl"
    )
    if special_package.is_file():
        payload = _load_pickle(special_package)
        candidates.append(
            _record_candidate(
                special_package,
                payload=payload,
                snapshot_key="post_failure_environment_snapshot",
                record_container="payload",
                records_key="fast_records",
                record_index=1,
                role="F",
                coverage=["exact_failed_case_F", "clarabel_svd_exception"],
                priority=0,
            )
        )
        candidates.append(
            _record_candidate(
                special_package,
                payload=payload,
                snapshot_key="post_failure_environment_snapshot",
                record_container="payload",
                records_key="fast_records",
                record_index=0,
                role="S",
                coverage=["stable_control_S", "historical_success"],
                priority=1,
            )
        )

    exact_a = (
        RUN_ROOT
        / "20260720_failed_interval_repair"
        / "solver_inputs"
        / "failure_A"
        / "exact_solver_input.pkl"
    )
    if exact_a.is_file():
        candidates.append(
            _exact_candidate(
                exact_a,
                role="C",
                coverage=["stable_control_C", "historical_exact_solver_input"],
                priority=2,
            )
        )

    for path in sorted(RUN_ROOT.glob(EXACT_INPUT_GLOB)):
        if path == exact_a or _is_forbidden(path):
            continue
        candidates.append(
            _exact_candidate(
                path,
                role="historical",
                coverage=[
                    "historical_exact_solver_input",
                    "historical_numerical_failure",
                ],
                priority=10,
            )
        )

    for path in sorted(RUN_ROOT.glob(CHECKPOINT_GLOB)):
        if _is_forbidden(path):
            continue
        payload = _load_pickle(path)
        snapshot = payload.get("environment_snapshot", {})
        records = snapshot.get("last_fast_records", [])
        completed_updates = int(
            payload.get("trainer_state", {}).get("completed_update_count", 0)
        )
        for index in range(len(records)):
            candidates.append(
                _record_candidate(
                    path,
                    payload=payload,
                    snapshot_key="environment_snapshot",
                    record_container="snapshot",
                    records_key="last_fast_records",
                    record_index=index,
                    role="historical",
                    coverage=[
                        "historical_success",
                        f"validated_update_{completed_updates}",
                        (
                            "soft_fairness_update_4"
                            if completed_updates == 4
                            else "pre_soft_fairness"
                        ),
                    ],
                    priority=20 + completed_updates,
                )
            )

    for path in sorted(RUN_ROOT.glob(FAILURE_PACKAGE_GLOB)):
        if path == special_package or _is_forbidden(path):
            continue
        payload = _load_pickle(path)
        if "post_failure_environment_snapshot" in payload:
            for index in range(len(payload.get("fast_records", []))):
                candidates.append(
                    _record_candidate(
                        path,
                        payload=payload,
                        snapshot_key="post_failure_environment_snapshot",
                        record_container="payload",
                        records_key="fast_records",
                        record_index=index,
                        role="historical",
                        coverage=[
                            "historical_failure_package",
                            "invalid_psd_or_power_or_null_utility",
                        ],
                        priority=40,
                    )
                )
        if "pre_action_environment_snapshot" in payload:
            records = payload["pre_action_environment_snapshot"].get(
                "last_fast_records", []
            )
            for index in range(len(records)):
                candidates.append(
                    _record_candidate(
                        path,
                        payload=payload,
                        snapshot_key="pre_action_environment_snapshot",
                        record_container="snapshot",
                        records_key="last_fast_records",
                        record_index=index,
                        role="historical",
                        coverage=["pre_failure_historical_success"],
                        priority=50,
                    )
                )

    ordered = sorted(
        candidates,
        key=lambda row: (
            int(row["priority"]),
            row["source_path"],
            int(row.get("record_index", -1)),
        ),
    )
    unique: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    seen_solver_inputs: dict[str, str] = {}
    role_counts = {"F": 0, "S": 0, "C": 0}
    historical_index = 0
    for candidate in ordered:
        solver_hash = candidate["solver_input_hash"]
        if solver_hash in seen_solver_inputs:
            duplicate_rows.append(
                {
                    "source_path": candidate["source_path"],
                    "record_index": candidate.get("record_index"),
                    "solver_input_hash": solver_hash,
                    "duplicate_of": seen_solver_inputs[solver_hash],
                }
            )
            continue
        role = candidate["role"]
        if role in role_counts:
            role_counts[role] += 1
            case_id = role if role_counts[role] == 1 else f"{role}_{role_counts[role]}"
        else:
            historical_index += 1
            case_id = f"H{historical_index:02d}"
        row = {
            key: value
            for key, value in candidate.items()
            if key != "priority"
        }
        row["case_id"] = case_id
        seen_solver_inputs[solver_hash] = case_id
        unique.append(row)

    forbidden_files = sorted(
        _relative(path)
        for marker in FORBIDDEN_ARTIFACT_MARKERS
        for path in RUN_ROOT.glob(f"**/*{marker}*")
        if path.is_file()
    )
    return {
        "schema_version": "stage2_production_basis_corpus_manifest_v1",
        "target_case_count": 20,
        "case_count": len(unique),
        "target_reached": len(unique) >= 20,
        "deduplication_rule": (
            "exact solver input after checkpoint/state, action/placement, "
            "physical-state, channel, schedule, and configuration hashing"
        ),
        "cases": unique,
        "duplicate_count": len(duplicate_rows),
        "duplicates": duplicate_rows,
        "forbidden_artifact_markers": list(FORBIDDEN_ARTIFACT_MARKERS),
        "forbidden_artifacts_excluded": forbidden_files,
        "policy_updates_run_by_audit": 0,
        "optimizer_steps_run_by_audit": 0,
        "checkpoint_005_created_by_audit": False,
    }


def physical_covariance_hash(
    analog: np.ndarray,
    communication_covariance: np.ndarray,
    sensing_covariance: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    F = np.asarray(analog, dtype=complex)
    C = np.asarray(communication_covariance, dtype=complex)
    S = np.asarray(sensing_covariance, dtype=complex)
    for rb in range(F.shape[0]):
        for user in range(C.shape[0]):
            _update_hash(digest, F[rb] @ C[user, rb] @ F[rb].conjugate().T)
        _update_hash(digest, F[rb] @ S[rb] @ F[rb].conjugate().T)
    return digest.hexdigest()


def normalized_physical_covariance_difference(
    left_analog: np.ndarray,
    left_communication: np.ndarray,
    left_sensing: np.ndarray,
    right_analog: np.ndarray,
    right_communication: np.ndarray,
    right_sensing: np.ndarray,
) -> float:
    left_f = np.asarray(left_analog, dtype=complex)
    right_f = np.asarray(right_analog, dtype=complex)
    left_c = np.asarray(left_communication, dtype=complex)
    right_c = np.asarray(right_communication, dtype=complex)
    left_s = np.asarray(left_sensing, dtype=complex)
    right_s = np.asarray(right_sensing, dtype=complex)
    if left_f.shape != right_f.shape or left_c.shape != right_c.shape:
        raise ValueError("covariance comparisons require matching dimensions")

    difference_squared = 0.0
    left_squared = 0.0
    right_squared = 0.0
    for rb in range(left_f.shape[0]):
        left_gram = left_f[rb].conjugate().T @ left_f[rb]
        right_gram = right_f[rb].conjugate().T @ right_f[rb]
        cross_gram = left_f[rb].conjugate().T @ right_f[rb]
        blocks = [
            *((left_c[user, rb], right_c[user, rb]) for user in range(left_c.shape[0])),
            (left_s[rb], right_s[rb]),
        ]
        for left_covariance, right_covariance in blocks:
            left_norm_squared = float(
                np.real(
                    np.trace(
                        left_covariance
                        @ left_gram
                        @ left_covariance
                        @ left_gram
                    )
                )
            )
            right_norm_squared = float(
                np.real(
                    np.trace(
                        right_covariance
                        @ right_gram
                        @ right_covariance
                        @ right_gram
                    )
                )
            )
            cross = float(
                np.real(
                    np.trace(
                        left_covariance
                        @ cross_gram
                        @ right_covariance
                        @ cross_gram.conjugate().T
                    )
                )
            )
            difference_squared += max(
                left_norm_squared + right_norm_squared - 2.0 * cross,
                0.0,
            )
            left_squared += max(left_norm_squared, 0.0)
            right_squared += max(right_norm_squared, 0.0)
    denominator = max(
        np.sqrt(left_squared),
        np.sqrt(right_squared),
        np.finfo(float).tiny,
    )
    return float(np.sqrt(difference_squared) / denominator)
