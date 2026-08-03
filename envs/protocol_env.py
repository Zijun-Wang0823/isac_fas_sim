from __future__ import annotations

import copy
import hashlib
import time
from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.continuous_ports import (
    compute_continuous_switching_availability,
    compute_continuous_switching_cost,
    continuous_positions_to_coordinates,
    default_continuous_positions,
    normalized_to_continuous_positions,
)
from core.scientific_validity import (
    fd_result_is_usable,
    hbf_power_constraint_is_valid,
    resolve_scientific_qos,
)
from core.feasibility_qos import (
    FeasibilityAwareQoSConfig,
    active_relative_qos_violation,
    classify_feasibility,
    feasibility_aware_targets,
    relative_qos_satisfaction,
    service_to_arrival_ratio,
)
from core.metrics import (
    aggregate_cycle_metrics,
    compute_fast_reward,
    compute_top_reward,
    evaluate_fast_metrics,
)
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FixedSensingReference,
    build_fixed_sensing_reference,
)
from core.solver_advisory import set_solver_advisory_context
from core.ports import (
    compute_switching_cost,
    default_port_indices,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
)
from core.traffic import sample_poisson_arrivals
from core.queue_ledger import apply_queue_interval, offered_service_bits
from core.rate_decomposition import compute_five_stage_rate_decomposition
from core.switching_service import (
    compute_switching_availability,
    compute_top_reward_from_wallclock_metrics,
    compute_wallclock_cycle_metrics,
    switching_phase_metrics_from_fd,
    switching_interval_durations,
    zero_switching_phase_metrics,
)
from core.types import (
    ContinuousPlacementTopAction,
    CycleResult,
    FDResult,
    FastMetrics,
    SwitchingPhaseMetrics,
    SystemConfig,
    TopAction,
    WallClockCycleMetrics,
)
from policies.csi_aware_scheduler import (
    QueueAwareOrthogonalJointScheduler,
    default_heuristic_scheduler,
)
from policies.feature_extractors import extract_csi_summary_features
from solvers.codeword_gap import (
    csi_with_predecision_gap,
    compute_predecision_gap,
    realized_hbf_gap_and_metrics,
)
from solvers.covariance_factor import (
    factorize_fd_covariances,
    factorize_fd_covariances_compact,
)
from solvers.fd_large_array import solve_fd_large_array
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp
from solvers.fd_sdp import solve_fd_sdp
from solvers.hbf_als import approximate_hbf, hbf_to_fd_result
from solvers.hbf_analog_optimizer import fit_analog_candidate
from solvers.hbf_analog_refinement import frozen_a2_analog_design_config
from solvers.hbf_communication_preservation import (
    HBFCommunicationPreservationConfig,
    canonical_hbf_algorithm_mode,
    realized_gap_schema_version_for_mode,
    resolve_hbf_algorithm_config,
)
from solvers.hbf_hardware import HBFHardwareConfig, build_available_array_view


class ProtocolEnv:
    _CONTINUATION_STATE_VERSION = "protocol_env_continuation_v3_rate_reference"
    _CONTINUATION_FIELDS = (
        "user_positions",
        "object_positions",
        "mobility_elapsed_time",
        "previous_indices",
        "queue_lengths",
        "rate_history",
        "sensing_schedule_count_history",
        "violation_history",
        "last_queue_arrivals",
        "last_served_bits",
        "last_dropped_bits",
        "last_e_sw",
        "last_tau_sw",
        "last_duration",
        "previous_realized_gap_summary",
        "frozen_qos_upper_reference_bps",
        "frozen_qos_reference_bps",
        "frozen_qos_safe_reference_bps",
        "frozen_qos_target_bps",
        "frozen_qos_reference_floor_active",
        "last_predecision_reference_audit",
    )
    _HBF_RUNTIME_FIELDS = {
        "hbf_execution_required",
        "hbf_preservation_config",
        "hbf_mode_source",
        "canonical_hbf_algorithm_mode",
        "hbf_algorithm_metadata",
        "hbf_algorithm_hash",
        "realized_gap_schema_name",
        "realized_gap_schema_version",
    }

    def __init__(
        self,
        config: SystemConfig | None = None,
        *,
        user_positions: np.ndarray | None = None,
        object_positions: np.ndarray | None = None,
        user_velocities: np.ndarray | None = None,
        object_velocities: np.ndarray | None = None,
        scatterer_positions_comm: np.ndarray | None = None,
        scatterer_positions_sensing: np.ndarray | None = None,
        scene_scatterer_positions: np.ndarray | None = None,
        scene_scatterer_coefficients: np.ndarray | None = None,
        comm_scatterer_indices: np.ndarray | None = None,
        sensing_scatterer_indices: np.ndarray | None = None,
        channel_seed: int | None = None,
        gamma_min: float | None = None,
        rate_min: np.ndarray | None = None,
        circuit_power: float = 0.0,
        solver_kwargs: dict[str, Any] | None = None,
        fd_backend: str | None = None,
        use_hbf: bool = False,
        scheduler: Any | None = None,
        qos_config: FeasibilityAwareQoSConfig | None = None,
        hbf_preservation_config: HBFCommunicationPreservationConfig | None = None,
        hbf_algorithm_mode: str | None = None,
        restored_hbf_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.config = load_config() if config is None else config
        if hbf_preservation_config is not None and hbf_algorithm_mode is not None:
            if hbf_preservation_config.algorithm_mode != canonical_hbf_algorithm_mode(
                hbf_algorithm_mode
            ):
                raise ValueError(
                    "hbf_preservation_config conflicts with hbf_algorithm_mode"
                )
        requested_hbf = (
            hbf_preservation_config
            if hbf_preservation_config is not None
            else hbf_algorithm_mode
        )
        restored = {} if restored_hbf_metadata is None else dict(restored_hbf_metadata)
        schema_mode = requested_hbf or restored.get("persisted_hbf_mode") or restored.get(
            "canonical_hbf_algorithm_mode"
        )
        realized_gap_schema_version = (
            ""
            if schema_mode is None
            else realized_gap_schema_version_for_mode(schema_mode)
        )
        resolved_hbf, hbf_metadata = resolve_hbf_algorithm_config(
            requested_hbf,
            use_hbf=bool(use_hbf),
            layer2_gap_input_mode=self.config.layer2_gap_input_mode,
            restored_metadata=restored_hbf_metadata,
            system_config=self.config,
            realized_gap_schema_version=realized_gap_schema_version,
        )
        if hbf_metadata["hbf_execution_required"] and resolved_hbf is None:
            raise ValueError(
                "scientific HBF execution requires an explicit algorithm config"
            )
        self.hbf_execution_required = bool(hbf_metadata["hbf_execution_required"])
        self.hbf_preservation_config = resolved_hbf
        self.hbf_mode_source = str(hbf_metadata["hbf_mode_source"])
        self.canonical_hbf_algorithm_mode = str(
            hbf_metadata["canonical_hbf_algorithm_mode"]
        )
        self.hbf_algorithm_metadata = dict(hbf_metadata)
        self.hbf_algorithm_hash = str(
            hbf_metadata["effective_hbf_algorithm_hash"]
        )
        self.realized_gap_schema_version = str(
            hbf_metadata["realized_gap_schema_version"]
        )
        self.realized_gap_schema_name = (
            "covariance_semantic_realized_gap"
            if self.realized_gap_schema_version == "v2"
            else "historical_factor_space_realized_gap"
            if self.realized_gap_schema_version == "v1"
            else "disabled"
        )
        self.initial_user_positions = _position_matrix(
            "user_positions",
            _default_positions(self.config.num_users, offset_y=1.0)
            if user_positions is None
            else user_positions,
            self.config.num_users,
        )
        self.initial_object_positions = _position_matrix(
            "object_positions",
            _default_positions(self.config.num_objects, offset_y=-2.0, start_x=14.0)
            if object_positions is None
            else object_positions,
            self.config.num_objects,
        )
        self.user_positions = self.initial_user_positions.copy()
        self.object_positions = self.initial_object_positions.copy()
        self.user_velocities = _velocity_matrix(
            "user_velocities", user_velocities, self.config.num_users
        )
        self.object_velocities = _velocity_matrix(
            "object_velocities", object_velocities, self.config.num_objects
        )
        self.scene_rng = np.random.default_rng(self.config.random_seed + 17)
        self.scene_scatterer_positions = _scene_positions(
            self.config,
            scene_scatterer_positions,
            self.scene_rng,
        )
        self.scene_scatterer_coefficients = _scene_coefficients(
            self.config,
            scene_scatterer_coefficients,
            self.scene_rng,
        )
        self.comm_scatterer_indices = _scatterer_index_matrix(
            "comm_scatterer_indices",
            comm_scatterer_indices,
            self.config.num_users,
            max(self.config.comm_paths_per_link - 1, 0),
            self.config,
            self.scene_rng,
        )
        self.sensing_scatterer_indices = _scatterer_index_matrix(
            "sensing_scatterer_indices",
            sensing_scatterer_indices,
            self.config.num_objects,
            max(self.config.sensing_paths_per_link - 1, 0),
            self.config,
            self.scene_rng,
        )
        self.scatterer_positions_comm = (
            None
            if scatterer_positions_comm is None
            else np.asarray(scatterer_positions_comm, dtype=float)
        )
        self.scatterer_positions_sensing = (
            None
            if scatterer_positions_sensing is None
            else np.asarray(scatterer_positions_sensing, dtype=float)
        )
        self.channel_seed = (
            self.config.random_seed if channel_seed is None else int(channel_seed)
        )
        self.gamma_min, self.rate_min, self.qos_audit = resolve_scientific_qos(
            self.config, gamma_min, rate_min
        )
        self.circuit_power = float(circuit_power)
        self.use_hbf = bool(use_hbf)
        self.fd_backend = self.config.fd_backend if fd_backend is None else str(fd_backend)
        if self.fd_backend not in {"sdp", "large_array", "large_array_reduced_sdp"}:
            raise ValueError(
                "fd_backend must be 'sdp', 'large_array', or 'large_array_reduced_sdp'"
            )
        self.solver_kwargs = {"eps": 1.0e-4, "max_iters": 5_000}
        if solver_kwargs:
            self.solver_kwargs.update(solver_kwargs)
        self.scheduler = (
            default_heuristic_scheduler(self.config) if scheduler is None else scheduler
        )
        if self.hbf_execution_required:
            if hasattr(self.scheduler, "set_active_hbf_runtime"):
                self.scheduler.set_active_hbf_runtime(
                    self.hbf_algorithm_hash, self.realized_gap_schema_version
                )
            elif hasattr(self.scheduler, "set_active_hbf_algorithm_hash"):
                self.scheduler.set_active_hbf_algorithm_hash(self.hbf_algorithm_hash)
        scheduler_qos = getattr(self.scheduler, "qos_config", None)
        if qos_config is None:
            self.qos_config = (
                scheduler_qos
                if isinstance(scheduler_qos, FeasibilityAwareQoSConfig)
                else FeasibilityAwareQoSConfig(
                    enabled=False,
                    absolute_target_bps=float(np.max(self.rate_min)),
                )
            )
        else:
            self.qos_config = qos_config
        if (
            isinstance(self.scheduler, QueueAwareOrthogonalJointScheduler)
            and self.scheduler.qos_config.checksum() != self.qos_config.checksum()
        ):
            raise ValueError("environment and scheduler QoS configurations must match")
        self.traffic_rng = np.random.default_rng(self.config.random_seed)
        self.reset()

    def reset(self) -> None:
        if hasattr(self.scheduler, "reset_history"):
            self.scheduler.reset_history()
        self.user_positions = self.initial_user_positions.copy()
        self.object_positions = self.initial_object_positions.copy()
        self.mobility_elapsed_time = 0.0
        if self.config.port_position_mode == "continuous":
            self.previous_indices = None
            self.current_positions_meters = default_continuous_positions(self.config)
            self.last_switching = compute_continuous_switching_cost(
                self.current_positions_meters,
                self.current_positions_meters,
                self.config,
            )
        else:
            self.previous_indices = default_port_indices(self.config)
            self.current_positions_meters = None
            self.last_switching = compute_switching_cost(
                self.previous_indices, self.previous_indices, self.config
            )
        self.queue_lengths = self.config.initial_queue_bits.copy()
        self.rate_history = np.zeros(self.config.num_users, dtype=float)
        self.sensing_schedule_count_history = np.zeros(
            self.config.num_objects, dtype=float
        )
        self.violation_history = np.zeros(self.config.num_users, dtype=float)
        self.last_queue_arrivals = np.zeros(self.config.num_users, dtype=float)
        self.last_served_bits = np.zeros(self.config.num_users, dtype=float)
        self.last_dropped_bits = np.zeros(self.config.num_users, dtype=float)
        self.last_e_sw = 0.0
        self.last_tau_sw = 0.0
        self.last_duration = self.config.duration_min
        self.last_factor_result = None
        self.last_hbf_result = None
        self.last_fast_records: list[dict[str, Any]] = []
        self.last_switching_availability = None
        self.last_switching_phase_metrics = None
        self.last_wallclock_metrics: WallClockCycleMetrics | None = None
        self.previous_realized_gap_summary = np.zeros((self.config.num_rb, 6), dtype=float)
        self.frozen_qos_upper_reference_bps = self.rate_min.copy()
        self.frozen_qos_reference_bps = self.rate_min.copy()
        self.frozen_qos_safe_reference_bps = self.rate_min.copy()
        self.frozen_qos_target_bps = self.rate_min.copy()
        self.frozen_qos_reference_floor_active = np.zeros(
            self.config.num_users, dtype=bool
        )
        self.last_predecision_reference_audit: dict[str, Any] = {
            "enabled": False,
            "upper_reference_rate_bps": self.frozen_qos_upper_reference_bps.copy(),
            "reference_rate_bps": self.frozen_qos_reference_bps.copy(),
            "safe_reference_rate_bps": self.frozen_qos_safe_reference_bps.copy(),
            "target_rate_bps": self.frozen_qos_target_bps.copy(),
            "qos_config_hash": self.qos_config.checksum(),
        }
        self.last_layer2_gap_audit: list[dict[str, Any]] = []
        self.fixed_sensing_reference_cache: dict[str, FixedSensingReference] = {}
        self.last_fixed_sensing_references: list[dict[str, Any]] = []
        self.last_queue_ledgers = []

    def get_full_snapshot(self) -> dict[str, Any]:
        """Capture every mutable state that can affect a future transition."""

        excluded = {"config", "scheduler"}
        state = {
            key: copy.deepcopy(value)
            for key, value in self.__dict__.items()
            if key not in excluded and key not in {"traffic_rng", "scene_rng"}
        }
        state["traffic_rng_state"] = copy.deepcopy(self.traffic_rng.bit_generator.state)
        state["scene_rng_state"] = copy.deepcopy(self.scene_rng.bit_generator.state)
        state["scheduler_state"] = copy.deepcopy(getattr(self.scheduler, "__dict__", {}))
        return state

    def restore_full_snapshot(self, snapshot: dict[str, Any]) -> None:
        state = copy.deepcopy(snapshot)
        traffic_state = state.pop("traffic_rng_state")
        scene_state = state.pop("scene_rng_state")
        scheduler_state = state.pop("scheduler_state")
        restore_audit = self._validate_hbf_restore_metadata(state, scheduler_state)
        for key in self._HBF_RUNTIME_FIELDS:
            state.pop(key, None)
        protected = {
            "config",
            "scheduler",
            "traffic_rng",
            "scene_rng",
            *self._HBF_RUNTIME_FIELDS,
        }
        for key in tuple(self.__dict__):
            if key not in protected and key not in state:
                delattr(self, key)
        for key, value in state.items():
            setattr(self, key, value)
        self.traffic_rng.bit_generator.state = traffic_state
        self.scene_rng.bit_generator.state = scene_state
        if hasattr(self.scheduler, "__dict__"):
            self.scheduler.__dict__.clear()
            self.scheduler.__dict__.update(scheduler_state)
        self._validate_restored_scheduler_runtime(restore_audit)

    def get_continuation_state(self) -> dict[str, Any]:
        """Capture the compact state required to reproduce the next transition."""

        scheduler_state = {
            key: copy.deepcopy(value)
            for key, value in getattr(self.scheduler, "__dict__", {}).items()
            if key != "config"
        }
        continuation = {
            "schema_version": self._CONTINUATION_STATE_VERSION,
            "hbf_runtime_metadata": self._hbf_runtime_metadata(),
            "fields": {
                key: copy.deepcopy(getattr(self, key))
                for key in self._CONTINUATION_FIELDS
            },
            "traffic_rng_state": copy.deepcopy(self.traffic_rng.bit_generator.state),
            "scene_rng_state": copy.deepcopy(self.scene_rng.bit_generator.state),
            "scheduler_state": scheduler_state,
        }
        if self.config.port_position_mode == "continuous":
            continuation["current_positions_meters"] = copy.deepcopy(
                self.current_positions_meters
            )
        return continuation

    def restore_continuation_state(self, state: dict[str, Any]) -> None:
        """Restore a state produced by :meth:`get_continuation_state`."""

        if state.get("schema_version") != self._CONTINUATION_STATE_VERSION:
            raise ValueError("incompatible protocol continuation-state schema")
        restore_audit = self._validate_hbf_restore_metadata(
            state.get("hbf_runtime_metadata", {}), state.get("scheduler_state", {})
        )
        fields = state.get("fields", {})
        missing = [key for key in self._CONTINUATION_FIELDS if key not in fields]
        if missing:
            raise ValueError(f"protocol continuation state is missing fields: {missing}")
        for key in self._CONTINUATION_FIELDS:
            setattr(self, key, copy.deepcopy(fields[key]))
        if self.config.port_position_mode == "continuous":
            if "current_positions_meters" not in state:
                raise ValueError(
                    "continuous protocol continuation state is missing positions"
                )
            self.current_positions_meters = copy.deepcopy(
                state["current_positions_meters"]
            )
        self.traffic_rng.bit_generator.state = copy.deepcopy(state["traffic_rng_state"])
        self.scene_rng.bit_generator.state = copy.deepcopy(state["scene_rng_state"])
        scheduler_state = state.get("scheduler_state", {})
        scheduler_dict = getattr(self.scheduler, "__dict__", None)
        if scheduler_dict is not None:
            config = scheduler_dict.get("config", self.config)
            scheduler_dict.clear()
            scheduler_dict["config"] = config
            scheduler_dict.update(copy.deepcopy(scheduler_state))
        self._validate_restored_scheduler_runtime(restore_audit)

    def _hbf_runtime_metadata(self) -> dict[str, Any]:
        runtime = {
            "hbf_execution_required": bool(self.hbf_execution_required),
            "use_hbf": bool(self.use_hbf),
            "layer2_gap_input_mode": str(self.config.layer2_gap_input_mode),
            "hbf_mode_source": str(self.hbf_mode_source),
            "persisted_hbf_mode": str(
                self.hbf_algorithm_metadata.get("persisted_hbf_mode", "")
            ),
            "canonical_hbf_algorithm_mode": str(
                self.canonical_hbf_algorithm_mode
            ),
            "effective_hbf_algorithm_hash": str(self.hbf_algorithm_hash),
            "legacy_normalized_config_hash": str(
                self.hbf_algorithm_metadata.get("legacy_normalized_config_hash", "")
            ),
            "hbf_algorithm_hash_schema": str(
                self.hbf_algorithm_metadata.get("hbf_algorithm_hash_schema", "")
            ),
            "realized_gap_schema_name": str(self.realized_gap_schema_name),
            "realized_gap_schema_version": str(self.realized_gap_schema_version),
        }
        if "stage2_numerical_schema" in self.hbf_algorithm_metadata:
            for key in (
                "stage2_numerical_schema",
                "stage2_basis_name",
                "stage2_primary_basis_name",
                "stage2_fallback_basis_name",
                "stage2_numerical_contract_hash",
                "stage2_candidate_contract_hash",
                "stage2_realization_contract_hash",
                "stage2_scaling_rule_version",
                "stage2_cone_label_schema",
                "stage2_inverse_mapping_schema",
                "stage2_fallback_inverse_mapping_schema",
                "stage2_realization_mapping",
                "stage2_covariance_authority",
                "stage2_final_metric_authority",
                "stage2_reward_authority",
                "stage2_approved_exception_type",
                "stage2_approved_exception_message_contains",
                "stage2_fallback_classifier",
                "stage2_failure_allowlist_hash",
            ):
                if key in self.hbf_algorithm_metadata:
                    runtime[key] = str(self.hbf_algorithm_metadata[key])
        return runtime

    def _validate_hbf_restore_metadata(
        self, saved_state: dict[str, Any], scheduler_state: dict[str, Any]
    ) -> dict[str, bool]:
        nested = saved_state.get("hbf_algorithm_metadata", {})
        runtime = saved_state.get("hbf_runtime_metadata", saved_state)
        saved_mode = str(
            runtime.get("canonical_hbf_algorithm_mode")
            or nested.get("canonical_hbf_algorithm_mode")
            or runtime.get("persisted_hbf_mode")
            or nested.get("persisted_hbf_mode")
            or ""
        )
        saved_required = bool(
            runtime.get("hbf_execution_required", saved_mode not in {"", "disabled"})
        )
        if saved_required != bool(self.hbf_execution_required):
            raise ValueError("snapshot HBF execution state conflicts with active environment")
        if self.hbf_execution_required and saved_mode:
            saved_canonical = canonical_hbf_algorithm_mode(saved_mode)
            if saved_canonical != self.canonical_hbf_algorithm_mode:
                raise ValueError("snapshot HBF mode conflicts with active environment")
        saved_hash = str(
            runtime.get("effective_hbf_algorithm_hash")
            or runtime.get("hbf_algorithm_hash")
            or nested.get("effective_hbf_algorithm_hash")
            or nested.get("normalized_hbf_algorithm_hash")
            or ""
        )
        saved_schema = str(
            runtime.get("realized_gap_schema_version")
            or nested.get("realized_gap_schema_version")
            or ""
        )
        saved_numerical_schema = str(
            runtime.get("stage2_numerical_schema")
            or nested.get("stage2_numerical_schema")
            or "mode_specific_v8"
        )
        active_numerical_schema = str(
            self.hbf_algorithm_metadata.get(
                "stage2_numerical_schema", "mode_specific_v8"
            )
        )
        if saved_numerical_schema != active_numerical_schema:
            raise ValueError(
                "snapshot Stage-2 numerical schema conflicts with active environment"
            )
        saved_contract_hash = str(
            runtime.get("stage2_numerical_contract_hash")
            or nested.get("stage2_numerical_contract_hash")
            or ""
        )
        active_contract_hash = str(
            self.hbf_algorithm_metadata.get("stage2_numerical_contract_hash", "")
        )
        if saved_contract_hash != active_contract_hash:
            raise ValueError(
                "snapshot Stage-2 numerical contract conflicts with active environment"
            )
        has_calibration = self._scheduler_state_has_hbf_calibration(scheduler_state)
        return {
            "missing_mode_with_calibration": bool(
                self.hbf_execution_required and not saved_mode and has_calibration
            ),
            "missing_hash_with_calibration": bool(
                self.hbf_execution_required and not saved_hash and has_calibration
            ),
            "missing_schema_with_calibration": bool(
                self.hbf_execution_required and not saved_schema and has_calibration
            ),
        }

    @staticmethod
    def _scheduler_state_has_hbf_calibration(state: dict[str, Any]) -> bool:
        for key in ("hbf_calibration_sample_counts", "safe_residual_sample_counts"):
            values = state.get(key)
            if values is not None and np.any(np.asarray(values) > 0):
                return True
        return state.get("_audit_prior_state") is not None or state.get(
            "audit_prior_state"
        ) is not None

    def _validate_restored_scheduler_runtime(self, audit: dict[str, bool]) -> None:
        if not self.hbf_execution_required:
            return
        if audit["missing_mode_with_calibration"] or audit["missing_hash_with_calibration"]:
            self.scheduler.hbf_algorithm_hash = ""
            if hasattr(self.scheduler, "calibration_source"):
                self.scheduler.calibration_source["hbf_algorithm_hash"] = ""
        if audit["missing_schema_with_calibration"]:
            self.scheduler.realized_gap_schema_version = ""
            if hasattr(self.scheduler, "calibration_source"):
                self.scheduler.calibration_source["active_gap_schema"] = ""
        if hasattr(self.scheduler, "set_active_hbf_runtime"):
            self.scheduler.set_active_hbf_runtime(
                self.hbf_algorithm_hash, self.realized_gap_schema_version
            )
        elif hasattr(self.scheduler, "set_active_hbf_algorithm_hash"):
            self.scheduler.set_active_hbf_algorithm_hash(self.hbf_algorithm_hash)

    def get_top_state(self) -> dict[str, np.ndarray | float]:
        state = {
            "user_positions": self.user_positions.copy(),
            "object_positions": self.object_positions.copy(),
            "user_velocities": self.user_velocities.copy(),
            "object_velocities": self.object_velocities.copy(),
            "scene_scatterer_positions": self.scene_scatterer_positions.copy(),
            "scene_scatterer_coefficients_real": self.scene_scatterer_coefficients.real.copy(),
            "scene_scatterer_coefficients_imag": self.scene_scatterer_coefficients.imag.copy(),
            "comm_scatterer_indices": self.comm_scatterer_indices.copy(),
            "sensing_scatterer_indices": self.sensing_scatterer_indices.copy(),
            "rate_history": self.rate_history.copy(),
            "sensing_schedule_count_history": self.sensing_schedule_count_history.copy(),
            "violation_history": self.violation_history.copy(),
            "queue_lengths": self.queue_lengths.copy(),
            "e_sw_previous": float(self.last_e_sw),
            "tau_sw_previous": float(self.last_tau_sw),
            "duration_previous": float(self.last_duration),
        }
        if self.config.port_position_mode == "continuous":
            state["current_positions_meters"] = self.current_positions_meters.copy()
        else:
            state["previous_port_indices"] = self.previous_indices.copy()
        return state

    def _freeze_predecision_qos_reference(self) -> None:
        if not isinstance(self.scheduler, QueueAwareOrthogonalJointScheduler):
            self.frozen_qos_upper_reference_bps = self.rate_min.copy()
            self.frozen_qos_reference_bps = self.rate_min.copy()
            self.frozen_qos_safe_reference_bps = self.rate_min.copy()
            self.frozen_qos_target_bps = self.rate_min.copy()
            self.frozen_qos_reference_floor_active = np.zeros(
                self.config.num_users, dtype=bool
            )
            self.last_predecision_reference_audit = {
                "enabled": False,
                "upper_reference_rate_bps": self.frozen_qos_upper_reference_bps.copy(),
                "reference_rate_bps": self.frozen_qos_reference_bps.copy(),
                "safe_reference_rate_bps": self.frozen_qos_safe_reference_bps.copy(),
                "target_rate_bps": self.frozen_qos_target_bps.copy(),
                "reference_floor_active": self.frozen_qos_reference_floor_active.copy(),
                "qos_config_hash": self.qos_config.checksum(),
            }
            return
        if self.config.port_position_mode == "continuous":
            coordinates = continuous_positions_to_coordinates(
                self.current_positions_meters, self.config
            )
            array_view = build_available_array_view(
                self.config,
                continuous_positions_meters=self.current_positions_meters,
                coordinates=coordinates,
            )
        else:
            coordinates = index_to_coordinate(self.previous_indices, self.config)
            array_view = build_available_array_view(
                self.config, self.previous_indices, coordinates=coordinates
            )
        channel = generate_wideband_nearfield_channel(
            coordinates,
            self.user_positions,
            self.object_positions,
            self.config,
            scatterer_positions_comm=self._comm_scatterer_positions(),
            scatterer_positions_sensing=self._sensing_scatterer_positions(),
            scatterer_gains_comm=self._comm_scatterer_gains(),
            scatterer_gains_sensing=self._sensing_scatterer_gains(),
            random_seed=self.channel_seed,
            available_array_view=array_view,
        )
        csi, _ = csi_with_predecision_gap(
            channel,
            self.config,
            previous_realized_gap_summary=self.previous_realized_gap_summary,
            available_array_view=array_view,
        )
        reference_result = self.scheduler.compute_reference_rates(
            csi,
            self.queue_lengths.copy(),
            self.violation_history.copy(),
            self.sensing_schedule_count_history.copy(),
        )
        targets = feasibility_aware_targets(
            reference_result.safe_rate_bps, self.qos_config
        )
        self.frozen_qos_upper_reference_bps = (
            reference_result.upper_rate_bps.copy()
        )
        self.frozen_qos_reference_bps = reference_result.safe_rate_bps.copy()
        self.frozen_qos_safe_reference_bps = (
            targets.safe_reference_rate_bps.copy()
        )
        self.frozen_qos_target_bps = targets.target_rate_bps.copy()
        self.frozen_qos_reference_floor_active = (
            targets.reference_floor_active.copy()
        )
        if not self.qos_config.enabled:
            self.frozen_qos_target_bps = self.rate_min.copy()
        elif np.any(reference_result.cold_start_active):
            self.frozen_qos_target_bps[reference_result.cold_start_active] = (
                self.qos_config.absolute_target_bps
            )
        arrival_rate = (
            np.asarray(self.config.traffic_arrival_lambda, dtype=float)
            * float(self.config.packet_size_bits)
        )
        self.last_predecision_reference_audit = {
            "enabled": bool(self.qos_config.enabled),
            "upper_reference_rate_bps": self.frozen_qos_upper_reference_bps.copy(),
            "R_ref_upper_power_consistent_bps": (
                self.frozen_qos_upper_reference_bps.copy()
            ),
            "reference_rate_bps": self.frozen_qos_reference_bps.copy(),
            "safe_reference_rate_bps": self.frozen_qos_safe_reference_bps.copy(),
            "target_rate_bps": self.frozen_qos_target_bps.copy(),
            "reference_floor_active": self.frozen_qos_reference_floor_active.copy(),
            "reference_user_rb_indices": reference_result.user_rb_indices.copy(),
            "reference_user_rb_counts": reference_result.user_rb_counts.copy(),
            "reference_user_by_rb": reference_result.user_by_rb.copy(),
            "reference_object_by_rb": reference_result.object_by_rb.copy(),
            "reference_active_correlation_thresholds": (
                reference_result.active_correlation_thresholds.copy()
            ),
            "eta_hbf_used": reference_result.eta_hbf_used.copy(),
            "eta_mean_used": reference_result.eta_hbf_used.copy(),
            "safe_factor_used": reference_result.safe_factor_used.copy(),
            "calibration_sample_count": (
                reference_result.calibration_sample_count.copy()
            ),
            "safe_prior_used": reference_result.safe_prior_used.copy(),
            "raw_rate_bin": reference_result.raw_rate_bin.copy(),
            "reference_power_mode": reference_result.reference_power_mode,
            "active_rb_count": reference_result.active_rb_count,
            "total_power_budget": reference_result.total_power_budget,
            "P_reference_per_rb": reference_result.P_reference_per_rb,
            "cold_start_active": reference_result.cold_start_active.copy(),
            "cold_start_mode": reference_result.cold_start_mode,
            "calibration_ready": reference_result.calibration_ready.copy(),
            "sample_count": reference_result.calibration_sample_count.copy(),
            "prior_source": reference_result.prior_source,
            "prior_split_hash": reference_result.prior_split_hash,
            "hbf_realizability_factor": (
                self.scheduler.hbf_realizability_factor.copy()
            ),
            "eta_mean": self.scheduler.eta_mean.copy(),
            "eta_mean_sample_counts": (
                self.scheduler.eta_mean_sample_counts.copy()
            ),
            "safe_residual_sample_counts": (
                self.scheduler.safe_residual_sample_counts.copy()
            ),
            "g_safe": self.scheduler.g_safe.copy(),
            "g_raw_to_actual_sample_counts": (
                self.scheduler.safe_residual_sample_counts.copy()
            ),
            "calibration_source": dict(self.scheduler.calibration_source),
            "predicted_traffic_feasibility_class": tuple(
                classify_feasibility(
                    self.frozen_qos_reference_bps[user],
                    arrival_rate[user],
                    self.qos_config.absolute_target_bps,
                )
                for user in range(self.config.num_users)
            ),
            "qos_config_hash": self.qos_config.checksum(),
        }

    def _schedule_layer2(
        self,
        csi,
        *,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ):
        if isinstance(self.scheduler, QueueAwareOrthogonalJointScheduler):
            return self.scheduler.schedule(
                csi,
                q_buf=q_buf,
                rate_violation=rate_violation,
                sensing_history=sensing_history,
                rate_target=self.frozen_qos_target_bps,
                reference_rate_upper=self.frozen_qos_upper_reference_bps,
                reference_rate_safe=self.frozen_qos_safe_reference_bps,
            )
        return self.scheduler.schedule(
            csi,
            q_buf=q_buf,
            rate_violation=rate_violation,
            sensing_history=sensing_history,
        )

    def _active_qos_vectors(
        self, actual_rate_bps: np.ndarray, active_users: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        actual = np.asarray(actual_rate_bps, dtype=float)
        active = np.asarray(active_users, dtype=bool)
        gap_bps = np.where(
            active,
            np.maximum(self.frozen_qos_target_bps - actual, 0.0),
            0.0,
        )
        normalized = active_relative_qos_violation(
            actual,
            self.frozen_qos_target_bps,
            active,
            epsilon_bps=self.qos_config.epsilon_bps,
        )
        return gap_bps, normalized

    def _qos_interval_metrics(
        self, actual_rate_bps: np.ndarray, active_users: np.ndarray
    ) -> dict[str, Any]:
        gap_bps, normalized = self._active_qos_vectors(
            actual_rate_bps, active_users
        )
        arrival_rate = (
            np.asarray(self.config.traffic_arrival_lambda, dtype=float)
            * float(self.config.packet_size_bits)
        )
        return {
            "arrival_rate_bps": arrival_rate,
            "R_ref_upper_bps": self.frozen_qos_upper_reference_bps.copy(),
            "R_ref_proxy_bps": self.frozen_qos_upper_reference_bps.copy(),
            "R_ref_safe_bps": self.frozen_qos_safe_reference_bps.copy(),
            "R_ref_predecision_frozen_bps": self.frozen_qos_safe_reference_bps.copy(),
            "R_target_bps": self.frozen_qos_target_bps.copy(),
            "R_actual_hbf_bps": np.asarray(actual_rate_bps, dtype=float).copy(),
            "relative_qos_violation": normalized,
            "active_rate_violation_bps": gap_bps,
            "actual_qos_satisfaction": relative_qos_satisfaction(
                actual_rate_bps,
                self.frozen_qos_target_bps,
                epsilon_bps=self.qos_config.epsilon_bps,
            ),
            "relative_qos_satisfaction": relative_qos_satisfaction(
                actual_rate_bps,
                self.frozen_qos_target_bps,
                epsilon_bps=self.qos_config.epsilon_bps,
            ),
            "actual_qos_deficit_bps": gap_bps,
            "actual_service_to_arrival_ratio": service_to_arrival_ratio(
                actual_rate_bps,
                arrival_rate,
                epsilon_bps=self.qos_config.epsilon_bps,
            ),
            "reference_floor_active": self.frozen_qos_reference_floor_active.copy(),
            "predicted_traffic_feasibility_class": self.last_predecision_reference_audit.get(
                "predicted_traffic_feasibility_class",
                tuple("fixed_qos_policy" for _ in range(self.config.num_users)),
            ),
            "qos_config_hash": self.qos_config.checksum(),
        }

    def _fixed_sensing_reference_for_interval(
        self,
        schedule,
        *,
        physical_state_hash: str,
        user_positions: np.ndarray | None = None,
        object_positions: np.ndarray | None = None,
    ) -> FixedSensingReference | None:
        if (
            self.config.sensing_objective_mode
            != FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
        ):
            return None
        predecision_hash = _stable_array_hash(
            self.queue_lengths,
            self.violation_history,
            self.sensing_schedule_count_history,
            self.frozen_qos_target_bps,
            self.previous_realized_gap_summary,
        )
        cache_key = hashlib.sha256(
            (
                "fixed_sensing_reference_v1|"
                + str(physical_state_hash)
                + "|"
                + predecision_hash
            ).encode("ascii")
        ).hexdigest()
        cached = self.fixed_sensing_reference_cache.get(cache_key)
        if cached is not None:
            self.last_fixed_sensing_references.append(
                {
                    **cached.audit(),
                    "cache_key": cache_key,
                    "cache_hit": True,
                    "reference_fd_status": "cache_reuse_no_solve",
                    "reference_fd_audit": None,
                }
            )
            return cached

        if self.config.port_position_mode == "continuous":
            reference_positions = default_continuous_positions(self.config)
            reference_coordinates = continuous_positions_to_coordinates(
                reference_positions, self.config
            )
            reference_view = build_available_array_view(
                self.config,
                continuous_positions_meters=reference_positions,
                coordinates=reference_coordinates,
            )
        else:
            reference_indices = default_port_indices(self.config)
            reference_coordinates = index_to_coordinate(
                reference_indices, self.config
            )
            reference_view = build_available_array_view(
                self.config,
                reference_indices,
                coordinates=reference_coordinates,
            )
        resolved_user_positions = (
            self.user_positions
            if user_positions is None
            else np.asarray(user_positions, dtype=float)
        )
        resolved_object_positions = (
            self.object_positions
            if object_positions is None
            else np.asarray(object_positions, dtype=float)
        )
        reference_channel = generate_wideband_nearfield_channel(
            reference_coordinates,
            resolved_user_positions,
            resolved_object_positions,
            self.config,
            scatterer_positions_comm=self._comm_scatterer_positions(),
            scatterer_positions_sensing=self._sensing_scatterer_positions(),
            scatterer_gains_comm=self._comm_scatterer_gains(),
            scatterer_gains_sensing=self._sensing_scatterer_gains(),
            random_seed=self.channel_seed,
            available_array_view=reference_view,
        )
        reference_csi, _ = csi_with_predecision_gap(
            reference_channel,
            self.config,
            previous_realized_gap_summary=self.previous_realized_gap_summary,
            available_array_view=reference_view,
        )
        reference_schedule = self._schedule_layer2(
            reference_csi,
            q_buf=self.queue_lengths.copy(),
            rate_violation=self.violation_history.copy(),
            sensing_history=self.sensing_schedule_count_history.copy(),
        )
        reference_fd = self._solve_fd(reference_channel, reference_schedule)
        if not fd_result_is_usable(reference_fd, self.config):
            raise RuntimeError(
                "canonical fixed-reference FD result is not scientifically usable"
            )
        fit = fit_analog_candidate(
            reference_fd,
            reference_channel,
            reference_schedule,
            self.config.rb_frequencies,
            self.config.carrier_frequency,
            HBFHardwareConfig.from_system_config(self.config),
            reference_view,
            frozen_a2_analog_design_config(),
            sensing_weights=np.ones(
                (self.config.num_objects, self.config.num_rb), dtype=float
            ),
        )
        fixed = build_fixed_sensing_reference(
            fit.F_RF_by_rb,
            reference_channel.a,
            self.config,
            geometry=self.config.sensing_fixed_reference_geometry,
            analog_mode=self.config.sensing_fixed_reference_analog_mode,
            state_hash=cache_key,
            schedule=reference_schedule,
            sensing_weights=np.ones(
                (self.config.num_objects, self.config.num_rb), dtype=float
            ),
            total_power=self.config.p_max,
        )
        if not fixed.valid:
            raise RuntimeError(
                f"canonical fixed sensing reference is invalid: {fixed.status}"
            )
        self.fixed_sensing_reference_cache[cache_key] = fixed
        self.last_fixed_sensing_references.append(
            {
                **fixed.audit(),
                "cache_key": cache_key,
                "cache_hit": False,
                "reference_fd_status": str(reference_fd.status),
                "reference_fd_audit": copy.deepcopy(reference_fd.audit or {}),
            }
        )
        return fixed

    def step_top(
        self, top_action: TopAction | ContinuousPlacementTopAction
    ) -> CycleResult:
        runtime = {
            "channel_build_seconds": 0.0,
            "layer2_scheduler_seconds": 0.0,
            "predecision_qos_fd_seconds": 0.0,
            "reduced_fd_seconds": 0.0,
            "fixed_reference_fd_seconds": 0.0,
            "reduced_fd_matrix_tensor_assembly_seconds": 0.0,
            "reduced_fd_decomposition_factorization_seconds": 0.0,
            "reduced_fd_per_rb_solve_search_seconds": 0.0,
            "reduced_fd_candidate_scoring_seconds": 0.0,
            "reduced_fd_reconstruction_postcheck_seconds": 0.0,
            "reduced_fd_python_orchestration_allocation_seconds": 0.0,
            "reduced_fd_unattributed_seconds": 0.0,
            "reduced_fd_input_validation_seconds": 0.0,
            "reduced_fd_tensor_matrix_preparation_seconds": 0.0,
            "reduced_fd_cvxpy_expression_problem_construction_seconds": 0.0,
            "reduced_fd_canonicalization_get_problem_data_seconds": 0.0,
            "reduced_fd_result_extraction_seconds": 0.0,
            "reduced_fd_covariance_assembly_seconds": 0.0,
            "reduced_fd_validation_audit_seconds": 0.0,
            "reduced_fd_detailed_python_orchestration_seconds": 0.0,
            "reduced_fd_detailed_unattributed_seconds": 0.0,
            "phase1_1a_seconds": 0.0,
            "m4_stage1_seconds": 0.0,
            "m4_stage2_seconds": 0.0,
            "m4_stage2_primary_seconds": 0.0,
            "m4_stage2_cold_retry_seconds": 0.0,
            "m4_stage2_fallback_seconds": 0.0,
            "m4_total_solver_seconds": 0.0,
            "rate_domain_checks_seconds": 0.0,
            "psd_postcheck_repair_seconds": 0.0,
            "hbf_factorization_seconds": 0.0,
            "actual_hbf_metric_seconds": 0.0,
            "queue_switching_seconds": 0.0,
            "switching_service_protocol_seconds": 0.0,
            "switching_service_switch_decision_construction_seconds": 0.0,
            "switching_service_switch_cost_time_evaluation_seconds": 0.0,
            "switching_service_service_queue_update_seconds": 0.0,
            "switching_service_stage2_solve_seconds": 0.0,
            "switching_service_state_mutation_seconds": 0.0,
            "switching_service_protocol_postcheck_seconds": 0.0,
            "switching_service_python_orchestration_serialization_seconds": 0.0,
            "switching_service_unattributed_seconds": 0.0,
            "switching_service_end_to_end_seconds": 0.0,
            "switching_service_target_placement_application_seconds": 0.0,
            "switching_service_movement_distance_time_energy_seconds": 0.0,
            "switching_service_channel_rebuild_seconds": 0.0,
            "switching_service_scheduling_seconds": 0.0,
            "switching_service_reduced_fd_seconds": 0.0,
            "switching_service_phase1_seconds": 0.0,
            "switching_service_stage1_seconds": 0.0,
            "switching_service_detailed_stage2_seconds": 0.0,
            "switching_service_factorization_seconds": 0.0,
            "switching_service_actual_hbf_validation_seconds": 0.0,
            "switching_service_queue_arrival_service_drop_seconds": 0.0,
            "switching_service_reward_contribution_seconds": 0.0,
            "switching_service_hbf_orchestration_seconds": 0.0,
            "switching_service_detailed_orchestration_seconds": 0.0,
            "switching_service_detailed_unattributed_seconds": 0.0,
            "queue_bookkeeping_seconds": 0.0,
            "switching_phase_seconds": 0.0,
            "reward_assembly_seconds": 0.0,
        }
        self.last_runtime_breakdown = runtime
        self._runtime_reduced_fd_profile_enabled = False
        queue_started = time.perf_counter()
        top_action.validate(self.config)
        self.last_fixed_sensing_references = []
        set_solver_advisory_context(
            fast_interval=-1,
            solver_scope="predecision_qos_fd",
        )
        predecision_started = time.perf_counter()
        self._runtime_reduced_fd_profile_enabled = True
        try:
            self._freeze_predecision_qos_reference()
        finally:
            self._runtime_reduced_fd_profile_enabled = False
        runtime["predecision_qos_fd_seconds"] += (
            time.perf_counter() - predecision_started
        )
        switching_end_to_end_started = time.perf_counter()
        self._switching_service_detailed_children = {
            "target_placement_application_seconds": 0.0,
            "movement_distance_time_energy_seconds": 0.0,
            "channel_rebuild_seconds": 0.0,
            "scheduling_seconds": 0.0,
            "reduced_fd_seconds": 0.0,
            "phase1_seconds": 0.0,
            "stage1_seconds": 0.0,
            "stage2_seconds": 0.0,
            "factorization_seconds": 0.0,
            "actual_hbf_validation_seconds": 0.0,
            "queue_arrival_service_drop_seconds": 0.0,
            "reward_contribution_seconds": 0.0,
            "hbf_orchestration_seconds": 0.0,
        }
        if self.config.port_position_mode == "continuous":
            target_started = time.perf_counter()
            if not isinstance(top_action, ContinuousPlacementTopAction):
                raise TypeError("continuous mode requires ContinuousPlacementTopAction")
            target_positions = (
                self.current_positions_meters.copy()
                if top_action.stay
                else normalized_to_continuous_positions(
                    top_action.target_positions_normalized, self.config
                )
            )
            self._switching_service_detailed_children[
                "target_placement_application_seconds"
            ] += time.perf_counter() - target_started
            movement_started = time.perf_counter()
            switching = compute_continuous_switching_cost(
                self.current_positions_meters, target_positions, self.config
            )
            availability = compute_continuous_switching_availability(
                self.current_positions_meters, target_positions, self.config
            )
            self._switching_service_detailed_children[
                "movement_distance_time_energy_seconds"
            ] += time.perf_counter() - movement_started
            target_started = time.perf_counter()
            port_coordinates = continuous_positions_to_coordinates(
                target_positions, self.config
            )
            post_array_view = build_available_array_view(
                self.config,
                continuous_positions_meters=target_positions,
                coordinates=port_coordinates,
            )
            current_indices = None
            self._switching_service_detailed_children[
                "target_placement_application_seconds"
            ] += time.perf_counter() - target_started
        else:
            target_started = time.perf_counter()
            if not isinstance(top_action, TopAction):
                raise TypeError("discrete mode requires TopAction")
            current_indices = repair_or_raise_invalid_ports(
                top_action.port_indices, self.config
            )
            self._switching_service_detailed_children[
                "target_placement_application_seconds"
            ] += time.perf_counter() - target_started
            movement_started = time.perf_counter()
            switching = compute_switching_cost(
                self.previous_indices, current_indices, self.config
            )
            availability = compute_switching_availability(
                self.previous_indices, current_indices, self.config
            )
            self._switching_service_detailed_children[
                "movement_distance_time_energy_seconds"
            ] += time.perf_counter() - movement_started
            target_started = time.perf_counter()
            port_coordinates = index_to_coordinate(current_indices, self.config)
            post_array_view = build_available_array_view(
                self.config, current_indices, coordinates=port_coordinates
            )
            self._switching_service_detailed_children[
                "target_placement_application_seconds"
            ] += time.perf_counter() - target_started
        self.last_switching = switching
        self.last_switching_availability = availability
        self.last_queue_ledgers = []

        fast_metrics = []
        post_qos_residuals: list[float] = []
        self.last_fast_records = []
        self.last_layer2_gap_audit = []
        sensing_schedule_counts = np.zeros(self.config.num_objects, dtype=float)
        total_arrivals = np.zeros(self.config.num_users, dtype=float)
        total_served = np.zeros(self.config.num_users, dtype=float)
        total_dropped = np.zeros(self.config.num_users, dtype=float)
        queue_start = self.queue_lengths.copy()
        switching_service_started = time.perf_counter()
        switching_phase = self._compute_switching_phase(availability)
        switching_service_seconds = (
            time.perf_counter() - switching_service_started
        )
        runtime["switching_service_protocol_seconds"] += switching_service_seconds
        self._finalize_switching_service_microprofile(
            runtime,
            switching_service_seconds,
        )
        switching_end_to_end_seconds = (
            time.perf_counter() - switching_end_to_end_started
        )
        runtime["switching_service_end_to_end_seconds"] += (
            switching_end_to_end_seconds
        )
        self._finalize_switching_service_detailed_microprofile(
            runtime,
            switching_end_to_end_seconds,
        )
        runtime["queue_switching_seconds"] += time.perf_counter() - queue_started
        self.last_switching_phase_metrics = switching_phase
        total_arrivals += self._last_switch_arrivals
        total_served += self._last_switch_served
        total_dropped += self._last_switch_dropped
        self._advance_mobility(switching["tau_sw"])
        for _ in range(top_action.duration):
            set_solver_advisory_context(
                fast_interval=len(self.last_fast_records),
                solver_scope="",
            )
            queue_started = time.perf_counter()
            pilot_arrivals = sample_poisson_arrivals(
                self.config.traffic_arrival_lambda,
                self.config.pilot_time,
                self.config.packet_size_bits,
                self.traffic_rng,
            )
            total_arrivals += pilot_arrivals
            pilot_ledger = apply_queue_interval(
                queue_before=self.queue_lengths,
                arrivals_before_service=pilot_arrivals,
                arrivals_after_service=np.zeros(self.config.num_users),
                offered_service=np.zeros(self.config.num_users),
                queue_max_bits=self.config.queue_max_bits,
                backend="HBF" if self.use_hbf else "FD",
                phase="pilot",
                interval_index=len(self.last_queue_ledgers),
            )
            runtime["queue_bookkeeping_seconds"] += (
                time.perf_counter() - queue_started
            )
            self.last_queue_ledgers.append(pilot_ledger)
            self.queue_lengths = pilot_ledger.queue_after
            total_dropped += pilot_ledger.dropped_bits
            runtime["queue_switching_seconds"] += time.perf_counter() - queue_started
            self._advance_mobility(self.config.pilot_time)
            physical_state_hash = _stable_array_hash(
                self.user_positions,
                self.object_positions,
                self.user_velocities,
                self.object_velocities,
                self.scene_scatterer_positions,
                self.scene_scatterer_coefficients,
                self.comm_scatterer_indices,
                self.sensing_scatterer_indices,
                np.asarray([self.channel_seed], dtype=np.int64),
            )
            placement_hash = _stable_array_hash(port_coordinates)
            channel_started = time.perf_counter()
            channel = generate_wideband_nearfield_channel(
                port_coordinates,
                self.user_positions,
                self.object_positions,
                self.config,
                scatterer_positions_comm=self._comm_scatterer_positions(),
                scatterer_positions_sensing=self._sensing_scatterer_positions(),
                scatterer_gains_comm=self._comm_scatterer_gains(),
                scatterer_gains_sensing=self._sensing_scatterer_gains(),
                random_seed=self.channel_seed,
                available_array_view=post_array_view,
            )
            runtime["channel_build_seconds"] += time.perf_counter() - channel_started
            csi, pre_gap = csi_with_predecision_gap(
                channel,
                self.config,
                previous_realized_gap_summary=self.previous_realized_gap_summary,
                available_array_view=post_array_view,
            )
            q_buf = self.queue_lengths.copy()
            rate_violation = self.violation_history.copy()
            sensing_schedule_count_history = self.sensing_schedule_count_history.copy()
            realized_gap_history = self.previous_realized_gap_summary.copy()
            predecision_scheduler_state = copy.deepcopy(
                getattr(self.scheduler, "__dict__", {})
            )
            scheduler_started = time.perf_counter()
            schedule = self._schedule_layer2(
                csi,
                q_buf=q_buf,
                rate_violation=rate_violation,
                sensing_history=sensing_schedule_count_history,
            )
            diagnostic_schedule_override = getattr(
                self, "_diagnostic_active_schedule_override", None
            )
            if callable(diagnostic_schedule_override):
                schedule = diagnostic_schedule_override(
                    len(self.last_fast_records), schedule
                )
                schedule.validate(self.config)
            runtime["layer2_scheduler_seconds"] += (
                time.perf_counter() - scheduler_started
            )
            scheduler_diagnostics = self._scheduler_diagnostics_dict()
            set_solver_advisory_context(solver_scope="reduced_fd")
            reduced_fd_started = time.perf_counter()
            self._runtime_reduced_fd_profile_enabled = True
            try:
                fd_result = self._solve_fd(channel, schedule)
            finally:
                self._runtime_reduced_fd_profile_enabled = False
            runtime["reduced_fd_seconds"] += (
                time.perf_counter() - reduced_fd_started
            )
            set_solver_advisory_context(solver_scope="fixed_reference_fd")
            fixed_reference_started = time.perf_counter()
            self._runtime_reduced_fd_profile_enabled = True
            try:
                fixed_sensing_reference = self._fixed_sensing_reference_for_interval(
                    schedule,
                    physical_state_hash=physical_state_hash,
                )
            finally:
                self._runtime_reduced_fd_profile_enabled = False
            runtime["fixed_reference_fd_seconds"] += (
                time.perf_counter() - fixed_reference_started
            )
            fd_fast_metric = evaluate_fast_metrics(
                channel, fd_result, schedule, self.config
            )
            diagnostic_pre_hbf_hook = getattr(
                self, "_diagnostic_pre_hbf_hook", None
            )
            if callable(diagnostic_pre_hbf_hook):
                diagnostic_pre_hbf_hook(
                    {
                        "fast_interval_index": len(fast_metrics),
                        "physical_state_hash": physical_state_hash,
                        "placement_hash": placement_hash,
                        "channel": channel,
                        "schedule": schedule,
                        "fd_result": fd_result,
                    }
                )
            realized_gap = None
            hbf_fast_metric = None
            self.last_factor_result = None
            self.last_hbf_result = None
            if self.use_hbf or self.config.layer2_gap_input_mode == "predecision_and_history":
                set_solver_advisory_context(solver_scope="")
                realized_gap = realized_hbf_gap_and_metrics(
                    channel,
                    fd_result,
                    schedule,
                    self.config,
                    available_array_view=post_array_view,
                    hbf_preservation_config=self.hbf_preservation_config,
                    qos_target_bps=self.frozen_qos_target_bps,
                    gamma_min=self.gamma_min,
                    sensing_weights=np.ones(
                        (self.config.num_objects, self.config.num_rb), dtype=float
                    ),
                    fixed_sensing_reference=fixed_sensing_reference,
                )
                if (
                    realized_gap.realized_gap_schema_version
                    != self.realized_gap_schema_version
                ):
                    raise RuntimeError(
                        "realized HBF gap schema conflicts with active environment"
                    )
                hbf_fast_metric = realized_gap.hbf_metric
                self.last_factor_result = factorize_fd_covariances_compact(
                    fd_result, self.config
                )
                self.last_hbf_result = realized_gap.hbf_result
                self.previous_realized_gap_summary = realized_gap.rb_summary.copy()
                hbf_runtime = _hbf_runtime_components(
                    realized_gap.hbf_result.audit or {}
                )
                for name, value in hbf_runtime.items():
                    runtime[name] += value
            rate_decomposition = None
            if (
                self.last_factor_result is not None
                and self.last_hbf_result is not None
                and hbf_fast_metric is not None
            ):
                rate_decomposition = compute_five_stage_rate_decomposition(
                    channel,
                    schedule,
                    fd_result,
                    self.config,
                    compact_factor=self.last_factor_result,
                    hbf_result=self.last_hbf_result,
                    final_hbf_metric=hbf_fast_metric,
                    gamma_min=self.gamma_min,
                    qos_target_bps=self.frozen_qos_target_bps,
                )
            fast_metric = hbf_fast_metric if self.use_hbf and hbf_fast_metric is not None else fd_fast_metric
            post_qos_residuals.append(
                float(np.sum(np.maximum(fast_metric.qos_residual, 0.0)))
            )
            fast_metrics.append(fast_metric)
            sensing_schedule_counts += np.sum(schedule.M_s, axis=0)
            service_capacity = offered_service_bits(
                fast_metric.rate_per_user, self.config.data_time
            )
            queue_started = time.perf_counter()
            data_arrivals = sample_poisson_arrivals(
                self.config.traffic_arrival_lambda,
                self.config.data_time,
                self.config.packet_size_bits,
                self.traffic_rng,
            )
            total_arrivals += data_arrivals
            data_ledger = apply_queue_interval(
                queue_before=self.queue_lengths,
                arrivals_before_service=data_arrivals,
                arrivals_after_service=np.zeros(self.config.num_users),
                offered_service=service_capacity,
                queue_max_bits=self.config.queue_max_bits,
                backend=fast_metric.backend,
                phase="data",
                interval_index=len(self.last_queue_ledgers),
            )
            runtime["queue_bookkeeping_seconds"] += (
                time.perf_counter() - queue_started
            )
            self.last_queue_ledgers.append(data_ledger)
            self.queue_lengths = data_ledger.queue_after
            total_served += data_ledger.actual_served
            total_dropped += data_ledger.dropped_bits
            runtime["queue_switching_seconds"] += time.perf_counter() - queue_started
            self._observe_scheduler_outcome(
                schedule,
                fast_metric,
                data_ledger.actual_served,
                transition_valid=self._calibration_transition_valid(
                    fd_result, realized_gap
                ),
            )
            scheduler_diagnostics = self._scheduler_diagnostics_dict()
            qos_metrics = self._qos_interval_metrics(
                fast_metric.rate_per_user, np.any(schedule.M_c, axis=0)
            )
            if scheduler_diagnostics is not None:
                scheduler_diagnostics.update(
                    {
                        "actual_hbf_rate_bps": fast_metric.rate_per_user.copy(),
                        "actual_departure_bits": data_ledger.actual_served.copy(),
                        "queue_after_bits": self.queue_lengths.copy(),
                        **qos_metrics,
                    }
                )
            reward_started = time.perf_counter()
            fast_reward, fast_reward_breakdown = compute_fast_reward(
                fast_metric,
                rate_min=self.frozen_qos_target_bps,
                queue_lengths=self.queue_lengths,
                fd_result=None if fast_metric.backend == "HBF" else fd_result,
                schedule=schedule,
                config=self.config,
                qos_epsilon_bps=self.qos_config.epsilon_bps,
            )
            runtime["reward_assembly_seconds"] += time.perf_counter() - reward_started
            self.last_fast_records.append(
                {
                    "channel": channel,
                    "csi": csi,
                    "pre_gap": pre_gap,
                    "q_buf": q_buf,
                    "rate_violation": rate_violation,
                    "sensing_schedule_count_history": sensing_schedule_count_history,
                    "realized_gap_history": realized_gap_history,
                    "predecision_scheduler_state": predecision_scheduler_state,
                    "schedule": schedule,
                    "fd_result": fd_result,
                    "fd_fast_metric": fd_fast_metric,
                    "hbf_fast_metric": hbf_fast_metric,
                    "realized_gap": realized_gap,
                    "rate_decomposition": rate_decomposition,
                    "fast_metric": fast_metric,
                    "fast_reward": fast_reward,
                    "fast_reward_breakdown": fast_reward_breakdown,
                    "scheduler_diagnostics": scheduler_diagnostics,
                    "qos_metrics": copy.deepcopy(qos_metrics),
                    "predecision_qos_reference": copy.deepcopy(
                        self.last_predecision_reference_audit
                    ),
                    "fixed_sensing_reference": copy.deepcopy(
                        self.last_fixed_sensing_references[-1]
                        if self.last_fixed_sensing_references
                        else None
                    ),
                    "available_array_view": post_array_view,
                    "queue_ledger": data_ledger,
                    "queue_after": self.queue_lengths.copy(),
                    "fd_status": fd_result.status,
                    "physical_state_hash": physical_state_hash,
                    "channel_hash": _stable_array_hash(channel.h, channel.a),
                    "schedule_hash": _stable_array_hash(
                        schedule.M_c.astype(np.int8),
                        schedule.M_s.astype(np.int8),
                    ),
                    "placement_hash": placement_hash,
                }
            )
            self.last_layer2_gap_audit.append(
                {
                    "slot": len(self.last_fast_records) - 1,
                    "pre_gap_hash": _array_hash(pre_gap.rb_summary),
                    "schedule_hash": _array_hash(schedule.M_c.astype(np.int8))
                    + _array_hash(schedule.M_s.astype(np.int8)),
                    "realized_gap_hash": ""
                    if realized_gap is None
                    else _array_hash(realized_gap.rb_summary),
                    "current_realized_gap_in_current_observation": False,
                    "layer1_gap_visible": False,
                }
            )
            self._advance_mobility(self.config.data_time)

        reward_started = time.perf_counter()
        cycle = aggregate_cycle_metrics(
            fast_metrics,
            duration=top_action.duration,
            tau_sw=switching["tau_sw"],
            e_sw=switching["e_sw"],
            config=self.config,
            circuit_power=self.circuit_power,
            reward=0.0,
        )
        wallclock = compute_wallclock_cycle_metrics(
            switching_phase=switching_phase,
            post_metrics=fast_metrics,
            post_qos_residuals=post_qos_residuals,
            duration=top_action.duration,
            tau_sw=switching["tau_sw"],
            queue_start=queue_start,
            rate_min=self.frozen_qos_target_bps,
            config=self.config,
        )
        wallclock.arrivals = total_arrivals
        wallclock.served = total_served
        wallclock.ending_queues = self.queue_lengths.copy()
        wallclock.rate_violations = np.where(
            wallclock.active_users,
            np.maximum(
                self.frozen_qos_target_bps - wallclock.wallclock_rates, 0.0
            ),
            0.0,
        )
        self.last_wallclock_metrics = wallclock
        if self.config.top_reward_from_raw_wallclock_metrics:
            reward, reward_breakdown = compute_top_reward_from_wallclock_metrics(
                wallclock,
                switching_energy=switching["e_sw"],
                config=self.config,
                qos_epsilon_bps=self.qos_config.epsilon_bps,
            )
            cycle.rate_avg = wallclock.wallclock_rates.copy()
            cycle.active_users = wallclock.active_users.copy()
            cycle.sensing_avg = wallclock.wallclock_sensing
            cycle.cycle_time = wallclock.cycle_duration
            cycle.top_action_sensing_utility = (
                wallclock.wallclock_sensing
                if cycle.top_action_sensing_utility_valid
                else None
            )
        else:
            reward, reward_breakdown = compute_top_reward(
                cycle,
                rate_min=self.frozen_qos_target_bps,
                queue_lengths=self.queue_lengths,
                config=self.config,
                qos_epsilon_bps=self.qos_config.epsilon_bps,
            )
        cycle.reward = reward
        cycle.reward_breakdown = reward_breakdown
        runtime["reward_assembly_seconds"] += time.perf_counter() - reward_started
        rate_gap_bps, normalized_rate_gap = self._active_qos_vectors(
            cycle.rate_avg, cycle.active_users
        )
        rate_gap = (
            normalized_rate_gap if self.qos_config.enabled else rate_gap_bps
        )

        if self.config.port_position_mode == "continuous":
            self.current_positions_meters = target_positions.copy()
        else:
            self.previous_indices = current_indices.copy()
        self.rate_history = cycle.rate_avg.copy()
        self.sensing_schedule_count_history = (
            self.sensing_schedule_count_history + sensing_schedule_counts
        )
        self.violation_history = rate_gap
        self.last_queue_arrivals = total_arrivals
        self.last_served_bits = total_served
        self.last_dropped_bits = total_dropped
        self.last_e_sw = float(switching["e_sw"])
        self.last_tau_sw = float(switching["tau_sw"])
        self.last_duration = int(top_action.duration)
        cycle.queue_lengths = self.queue_lengths.copy()
        cycle.queue_arrivals = total_arrivals
        cycle.served_bits = total_served
        cycle.dropped_bits = total_dropped
        runtime["switching_phase_seconds"] = runtime["queue_switching_seconds"]
        self.last_runtime_breakdown = {key: float(value) for key, value in runtime.items()}
        return cycle

    def _compute_switching_phase(self, availability):
        detailed = getattr(
            self,
            "_switching_service_detailed_children",
            None,
        )
        if not isinstance(detailed, dict):
            detailed = {}
            self._switching_service_detailed_children = detailed
        self._switching_service_microprofile_children = {
            "switch_decision_construction_seconds": 0.0,
            "switch_cost_time_evaluation_seconds": 0.0,
            "service_queue_update_seconds": 0.0,
            "stage2_solve_seconds": 0.0,
            "state_mutation_seconds": 0.0,
            "protocol_postcheck_seconds": 0.0,
        }
        switch_decision_started = time.perf_counter()
        tau_sw = float(availability.switching_time)
        self.last_switching_interval_records = []
        self._last_switch_arrivals = np.zeros(self.config.num_users)
        self._last_switch_served = np.zeros(self.config.num_users)
        self._last_switch_dropped = np.zeros(self.config.num_users)
        durations = switching_interval_durations(tau_sw, self.config)
        if not durations:
            return zero_switching_phase_metrics(self.config, tau_sw)
        if self.config.switching_service_mode == "make_before_break":
            raise ValueError("make_before_break is not available without spare hardware")
        if self.config.switching_service_mode == "progressive_activation":
            raise ValueError("progressive_activation is not implemented in ProtocolEnv")
        blackout = bool(
            self.config.switching_service_mode == "global_blackout"
            or availability.num_survivors == 0
            or not self.config.switching_phase_use_survivor_array
        )
        if self.config.port_position_mode == "continuous":
            full_previous_view = build_available_array_view(
                self.config,
                continuous_positions_meters=self.current_positions_meters,
            )
            survivor_view = None if blackout else build_available_array_view(
                self.config,
                continuous_positions_meters=self.current_positions_meters,
                coordinates=full_previous_view.coordinates,
                available_mask=availability.survivor_mask,
                full_element_to_group=full_previous_view.ttd_group_index,
            )
        else:
            full_previous_view = build_available_array_view(
                self.config, self.previous_indices
            )
            survivor_view = None if blackout else build_available_array_view(
                self.config,
                self.previous_indices,
                coordinates=full_previous_view.coordinates,
                available_mask=availability.survivor_mask,
                full_element_to_group=full_previous_view.ttd_group_index,
            )
        self._switching_service_microprofile_children[
            "switch_decision_construction_seconds"
        ] += time.perf_counter() - switch_decision_started
        elapsed = 0.0
        weighted_rate = np.zeros(self.config.num_users)
        weighted_sensing = 0.0
        weighted_fd_slack = 0.0
        active_users = np.zeros(self.config.num_users, dtype=bool)
        last_schedule = None
        last_fd = None
        last_realized = None
        fixed_schedule = None
        fixed_fd = None
        previous_gap = self.previous_realized_gap_summary.copy()
        for interval_index, interval_duration in enumerate(durations):
            service_started = time.perf_counter()
            arrivals = sample_poisson_arrivals(
                self.config.traffic_arrival_lambda,
                interval_duration,
                self.config.packet_size_bits,
                self.traffic_rng,
            )
            self._last_switch_arrivals += arrivals
            self._switching_service_microprofile_children[
                "service_queue_update_seconds"
            ] += time.perf_counter() - service_started
            detailed["queue_arrival_service_drop_seconds"] = float(
                detailed.get("queue_arrival_service_drop_seconds", 0.0)
                + time.perf_counter()
                - service_started
            )
            metric = None
            channel = None
            csi = None
            pre_gap = None
            fd_result = None
            realized = None
            fixed_sensing_reference = None
            switching_state_hash = ""
            predecision_scheduler_state = copy.deepcopy(
                getattr(self.scheduler, "__dict__", {})
            )
            q_buf = self.queue_lengths.copy()
            rate_violation = self.violation_history.copy()
            sensing_history = self.sensing_schedule_count_history.copy()
            if not blackout:
                channel_started = time.perf_counter()
                users = self.user_positions + elapsed * self.user_velocities
                objects = self.object_positions + elapsed * self.object_velocities
                channel = generate_wideband_nearfield_channel(
                    survivor_view.coordinates,
                    users,
                    objects,
                    self.config,
                    scatterer_positions_comm=self._comm_scatterer_positions(),
                    scatterer_positions_sensing=self._sensing_scatterer_positions(),
                    scatterer_gains_comm=self._comm_scatterer_gains(),
                    scatterer_gains_sensing=self._sensing_scatterer_gains(),
                    random_seed=self.channel_seed,
                    available_array_view=survivor_view,
                )
                csi, pre_gap = csi_with_predecision_gap(
                    channel,
                    self.config,
                    previous_realized_gap_summary=previous_gap,
                    available_array_view=survivor_view,
                )
                detailed["channel_rebuild_seconds"] = float(
                    detailed.get("channel_rebuild_seconds", 0.0)
                    + time.perf_counter()
                    - channel_started
                )
                adaptive = self.config.switching_phase_scheduler_mode in {
                    "current_layer2_policy", "adaptive_latest_csi"
                }
                scheduling_started = time.perf_counter()
                if adaptive or fixed_schedule is None:
                    schedule = self._schedule_layer2(
                        csi,
                        q_buf=q_buf,
                        rate_violation=rate_violation,
                        sensing_history=sensing_history,
                    )
                    if fixed_schedule is None:
                        fixed_schedule = schedule
                else:
                    schedule = fixed_schedule
                scheduler_diagnostics = self._scheduler_diagnostics_dict()
                detailed["scheduling_seconds"] = float(
                    detailed.get("scheduling_seconds", 0.0)
                    + time.perf_counter()
                    - scheduling_started
                )
                reduced_fd_started = time.perf_counter()
                if self.config.switching_phase_reoptimize_fd or fixed_fd is None:
                    fd_result = self._solve_fd_with_config(channel, schedule, self.config)
                    if fixed_fd is None:
                        fixed_fd = fd_result
                else:
                    fd_result = fixed_fd
                detailed["reduced_fd_seconds"] = float(
                    detailed.get("reduced_fd_seconds", 0.0)
                    + time.perf_counter()
                    - reduced_fd_started
                )
                fd_metric = evaluate_fast_metrics(channel, fd_result, schedule, self.config)
                metric = fd_metric
                if self.use_hbf or self.config.layer2_gap_input_mode == "predecision_and_history":
                    hbf_started = time.perf_counter()
                    switching_state_hash = _stable_array_hash(
                        users,
                        objects,
                        self.user_velocities,
                        self.object_velocities,
                        self.scene_scatterer_positions,
                        self.scene_scatterer_coefficients,
                        self.comm_scatterer_indices,
                        self.sensing_scatterer_indices,
                        np.asarray([self.channel_seed], dtype=np.int64),
                    )
                    fixed_sensing_reference = (
                        self._fixed_sensing_reference_for_interval(
                            schedule,
                            physical_state_hash=switching_state_hash,
                            user_positions=users,
                            object_positions=objects,
                        )
                    )
                    realized = realized_hbf_gap_and_metrics(
                        channel,
                        fd_result,
                        schedule,
                        self.config,
                        available_array_view=survivor_view,
                        hbf_preservation_config=self.hbf_preservation_config,
                        qos_target_bps=self.frozen_qos_target_bps,
                        gamma_min=self.gamma_min,
                        sensing_weights=np.ones(
                            (self.config.num_objects, self.config.num_rb), dtype=float
                        ),
                        fixed_sensing_reference=fixed_sensing_reference,
                    )
                    realized_runtime = _hbf_runtime_components(
                        realized.hbf_result.audit or {}
                    )
                    hbf_elapsed = time.perf_counter() - hbf_started
                    phase1_seconds = float(
                        realized_runtime.get("phase1_1a_seconds", 0.0)
                    )
                    stage1_seconds = float(
                        realized_runtime.get("m4_stage1_seconds", 0.0)
                    )
                    stage2_seconds = float(
                        realized_runtime.get("m4_stage2_seconds", 0.0)
                    )
                    factorization_seconds = float(
                        realized_runtime.get("hbf_factorization_seconds", 0.0)
                    )
                    actual_validation_seconds = float(
                        realized_runtime.get("actual_hbf_metric_seconds", 0.0)
                        + realized_runtime.get(
                            "rate_domain_checks_seconds",
                            0.0,
                        )
                        + realized_runtime.get(
                            "psd_postcheck_repair_seconds",
                            0.0,
                        )
                    )
                    detailed["phase1_seconds"] = float(
                        detailed.get("phase1_seconds", 0.0) + phase1_seconds
                    )
                    detailed["stage1_seconds"] = float(
                        detailed.get("stage1_seconds", 0.0) + stage1_seconds
                    )
                    detailed["stage2_seconds"] = float(
                        detailed.get("stage2_seconds", 0.0) + stage2_seconds
                    )
                    detailed["factorization_seconds"] = float(
                        detailed.get("factorization_seconds", 0.0)
                        + factorization_seconds
                    )
                    detailed["actual_hbf_validation_seconds"] = float(
                        detailed.get("actual_hbf_validation_seconds", 0.0)
                        + actual_validation_seconds
                    )
                    measured_hbf_children = (
                        phase1_seconds
                        + stage1_seconds
                        + stage2_seconds
                        + factorization_seconds
                        + actual_validation_seconds
                    )
                    detailed["hbf_orchestration_seconds"] = float(
                        detailed.get("hbf_orchestration_seconds", 0.0)
                        + max(hbf_elapsed - measured_hbf_children, 0.0)
                    )
                    self._switching_service_microprofile_children[
                        "stage2_solve_seconds"
                    ] += float(realized_runtime.get("m4_stage2_seconds", 0.0))
                    if (
                        realized.realized_gap_schema_version
                        != self.realized_gap_schema_version
                    ):
                        raise RuntimeError(
                            "realized HBF gap schema conflicts with active environment"
                        )
                    previous_gap = realized.rb_summary.copy()
                    if self.use_hbf:
                        metric = realized.hbf_metric
                last_schedule, last_fd, last_realized = schedule, fd_result, realized
            if metric is None:
                metric = FastMetrics(
                    sinr=np.zeros((self.config.num_rb, self.config.num_users)),
                    rate_per_user=np.zeros(self.config.num_users),
                    sensing_score=0.0,
                    total_power=0.0,
                    backend="HBF" if self.use_hbf else "FD",
                    active_users=np.zeros(self.config.num_users, dtype=bool),
                )
            active_users |= metric.active_users
            service_started = time.perf_counter()
            offered = offered_service_bits(
                metric.rate_per_user,
                self.config.switching_phase_data_fraction * interval_duration,
            )
            ledger = apply_queue_interval(
                queue_before=self.queue_lengths,
                arrivals_before_service=arrivals,
                arrivals_after_service=np.zeros(self.config.num_users),
                offered_service=offered,
                queue_max_bits=self.config.queue_max_bits,
                backend=metric.backend,
                phase="switching",
                interval_index=interval_index,
            )
            self._switching_service_microprofile_children[
                "service_queue_update_seconds"
            ] += time.perf_counter() - service_started
            detailed["queue_arrival_service_drop_seconds"] = float(
                detailed.get("queue_arrival_service_drop_seconds", 0.0)
                + time.perf_counter()
                - service_started
            )
            mutation_started = time.perf_counter()
            self.last_queue_ledgers.append(ledger)
            self.queue_lengths = ledger.queue_after
            self._last_switch_served += ledger.actual_served
            self._last_switch_dropped += ledger.dropped_bits
            qos_metrics = self._qos_interval_metrics(
                metric.rate_per_user, metric.active_users
            )
            if last_schedule is not None:
                self._observe_scheduler_outcome(
                    last_schedule,
                    metric,
                    ledger.actual_served,
                    transition_valid=self._calibration_transition_valid(
                        fd_result, realized
                    ),
                )
                scheduler_diagnostics = self._scheduler_diagnostics_dict()
                if scheduler_diagnostics is not None:
                    scheduler_diagnostics.update(
                        {
                            "actual_hbf_rate_bps": metric.rate_per_user.copy(),
                            "actual_departure_bits": ledger.actual_served.copy(),
                            "queue_after_bits": self.queue_lengths.copy(),
                            **qos_metrics,
                        }
                    )
            self._switching_service_microprofile_children[
                "state_mutation_seconds"
            ] += time.perf_counter() - mutation_started
            postcheck_started = time.perf_counter()
            weighted_rate += interval_duration * metric.rate_per_user
            weighted_sensing += interval_duration * metric.sensing_score
            if fd_result is not None:
                weighted_fd_slack += interval_duration * float(
                    np.sum(np.maximum(fd_result.xi, 0.0))
                )
            self._switching_service_microprofile_children[
                "protocol_postcheck_seconds"
            ] += time.perf_counter() - postcheck_started
            detailed["reward_contribution_seconds"] = float(
                detailed.get("reward_contribution_seconds", 0.0)
                + time.perf_counter()
                - postcheck_started
            )
            self.last_switching_interval_records.append(
                {
                    "interval_index": interval_index,
                    "duration": interval_duration,
                    "absolute_time": self.mobility_elapsed_time + elapsed,
                    "backend": metric.backend,
                    "num_survivors": availability.num_survivors,
                    "schedule": last_schedule,
                    "fd_status": "not_solved_no_service" if fd_result is None else fd_result.status,
                    "queue_ledger": ledger,
                    "scheduler_diagnostics": scheduler_diagnostics
                    if last_schedule is not None
                    else None,
                    "qos_metrics": copy.deepcopy(qos_metrics),
                    "predecision_qos_reference": copy.deepcopy(
                        self.last_predecision_reference_audit
                    ),
                    "current_realized_gap_in_current_observation": False,
                    "channel": channel,
                    "csi": csi,
                    "pre_gap": pre_gap,
                    "q_buf": q_buf,
                    "rate_violation": rate_violation,
                    "sensing_schedule_count_history": sensing_history,
                    "predecision_scheduler_state": predecision_scheduler_state,
                    "fd_result": fd_result,
                    "realized_gap": realized,
                    "fixed_sensing_reference": copy.deepcopy(
                        fixed_sensing_reference
                    ),
                    "available_array_view": survivor_view,
                    "physical_state_hash": switching_state_hash,
                }
            )
            elapsed += interval_duration
        mutation_started = time.perf_counter()
        if last_realized is not None:
            self.previous_realized_gap_summary = last_realized.rb_summary.copy()
        self._switching_service_microprofile_children[
            "state_mutation_seconds"
        ] += time.perf_counter() - mutation_started
        postcheck_started = time.perf_counter()
        average_rate = weighted_rate / max(tau_sw, self.config.epsilon)
        average_sensing = weighted_sensing / max(tau_sw, self.config.epsilon)
        if last_fd is None:
            phase = zero_switching_phase_metrics(self.config, tau_sw)
            phase.rate_per_user = average_rate
            phase.sensing_score = average_sensing
            phase.active_users = active_users
            self._switching_service_microprofile_children[
                "protocol_postcheck_seconds"
            ] += time.perf_counter() - postcheck_started
            detailed["reward_contribution_seconds"] = float(
                detailed.get("reward_contribution_seconds", 0.0)
                + time.perf_counter()
                - postcheck_started
            )
            return phase
        fd_metric = evaluate_fast_metrics(channel, last_fd, last_schedule, self.config)
        phase = SwitchingPhaseMetrics(
            rate_per_user=average_rate,
            sensing_score=average_sensing,
            fd_slack=weighted_fd_slack / max(tau_sw, self.config.epsilon),
            schedule=last_schedule,
            fd_status=last_fd.status,
            service_duration=tau_sw,
            data_duty_factor=self.config.switching_phase_data_fraction,
            fd_backend=self.config.fd_backend,
            fd_dimension=survivor_view.num_available_elements,
            fd_solve_time=float((last_fd.audit or {}).get("fd_solve_time", 0.0)),
            fd_objective=float(last_fd.objective_value),
            fd_power_used=float(fd_metric.total_power),
            fd_fallback_reason=str((last_fd.audit or {}).get("fd_fallback_reason", "")),
            hbf_backend=self.config.hbf_architecture if last_realized is not None else "",
            hbf_status="hbf_approx" if last_realized is not None else "",
            hbf_power_before=0.0 if last_realized is None else last_realized.hbf_power_before,
            hbf_power_after=0.0 if last_realized is None else last_realized.hbf_power_after,
            hbf_power_target=0.0 if last_realized is None else last_realized.hbf_power_target,
            hbf_power_match_error=0.0 if last_realized is None else last_realized.hbf_power_match_error,
            hbf_power_match_pass=True if last_realized is None else last_realized.hbf_power_match_pass,
            hbf_qos_residual=0.0
            if last_realized is None
            else float(np.sum(np.maximum(last_realized.hbf_metric.qos_residual, 0.0))),
            metric_backend="HBF" if self.use_hbf and last_realized is not None else "FD",
            active_users=active_users,
        )
        self._switching_service_microprofile_children[
            "protocol_postcheck_seconds"
        ] += time.perf_counter() - postcheck_started
        detailed["reward_contribution_seconds"] = float(
            detailed.get("reward_contribution_seconds", 0.0)
            + time.perf_counter()
            - postcheck_started
        )
        return phase

    def _scheduler_diagnostics_dict(self) -> dict[str, Any] | None:
        diagnostics = getattr(self.scheduler, "last_diagnostics", None)
        if diagnostics is None:
            return None
        if hasattr(diagnostics, "to_dict"):
            return copy.deepcopy(diagnostics.to_dict())
        return copy.deepcopy(diagnostics)

    def _observe_scheduler_outcome(
        self,
        schedule,
        fast_metric: FastMetrics,
        actual_served_bits: np.ndarray,
        *,
        transition_valid: bool,
    ) -> None:
        observe = getattr(self.scheduler, "observe_outcome", None)
        if observe is None:
            return
        active = np.any(schedule.M_c, axis=0)
        violation = (
            active_relative_qos_violation(
                fast_metric.rate_per_user,
                self.frozen_qos_target_bps,
                active,
                epsilon_bps=self.qos_config.epsilon_bps,
            )
            if self.qos_config.enabled
            else np.where(
                active,
                np.maximum(
                    self.frozen_qos_target_bps - fast_metric.rate_per_user, 0.0
                ),
                0.0,
            )
        )
        observe(
            schedule,
            actual_hbf_rate=fast_metric.rate_per_user,
            actual_served_bits=actual_served_bits,
            active_rate_violation=violation,
            transition_valid=bool(transition_valid),
        )

    def _calibration_transition_valid(self, fd_result, realized_gap) -> bool:
        if fd_result is None or not fd_result_is_usable(fd_result, self.config):
            return False
        if not self.use_hbf:
            return True
        if realized_gap is None or realized_gap.hbf_result is None:
            return False
        hbf_result = realized_gap.hbf_result
        audit = hbf_result.audit or {}
        factors_finite = all(
            np.all(np.isfinite(value.real))
            and np.all(np.isfinite(value.imag))
            for value in (
                hbf_result.F_RF,
                hbf_result.F_RF_by_rb,
                hbf_result.F_BB,
                hbf_result.W_hbf,
            )
        )
        return bool(
            str(hbf_result.status).strip().lower() == "ok"
            and audit.get("hbf_hardware_feasibility_pass", False)
            and hbf_power_constraint_is_valid(hbf_result, self.config)
            and factors_finite
            and np.isfinite(hbf_result.approximation_error)
            and np.isfinite(float(audit.get("hbf_factorization_residual", np.nan)))
            and np.all(np.isfinite(realized_gap.hbf_metric.rate_per_user))
        )

    def _finalize_switching_service_microprofile(
        self,
        runtime: dict[str, float],
        parent_seconds: float,
    ) -> None:
        children = getattr(
            self,
            "_switching_service_microprofile_children",
            {},
        )
        mapping = {
            "switch_decision_construction_seconds": (
                "switching_service_switch_decision_construction_seconds"
            ),
            "switch_cost_time_evaluation_seconds": (
                "switching_service_switch_cost_time_evaluation_seconds"
            ),
            "service_queue_update_seconds": (
                "switching_service_service_queue_update_seconds"
            ),
            "stage2_solve_seconds": (
                "switching_service_stage2_solve_seconds"
            ),
            "state_mutation_seconds": (
                "switching_service_state_mutation_seconds"
            ),
            "protocol_postcheck_seconds": (
                "switching_service_protocol_postcheck_seconds"
            ),
        }
        child_total = 0.0
        for source, destination in mapping.items():
            value = max(float(children.get(source, 0.0)), 0.0)
            runtime[destination] += value
            child_total += value
        orchestration = max(float(parent_seconds) - child_total, 0.0)
        runtime[
            "switching_service_python_orchestration_serialization_seconds"
        ] += orchestration
        runtime["switching_service_unattributed_seconds"] += max(
            float(parent_seconds) - child_total - orchestration,
            0.0,
        )

    def _finalize_switching_service_detailed_microprofile(
        self,
        runtime: dict[str, float],
        parent_seconds: float,
    ) -> None:
        children = getattr(
            self,
            "_switching_service_detailed_children",
            {},
        )
        mapping = {
            "target_placement_application_seconds": (
                "switching_service_target_placement_application_seconds"
            ),
            "movement_distance_time_energy_seconds": (
                "switching_service_movement_distance_time_energy_seconds"
            ),
            "channel_rebuild_seconds": (
                "switching_service_channel_rebuild_seconds"
            ),
            "scheduling_seconds": "switching_service_scheduling_seconds",
            "reduced_fd_seconds": "switching_service_reduced_fd_seconds",
            "phase1_seconds": "switching_service_phase1_seconds",
            "stage1_seconds": "switching_service_stage1_seconds",
            "stage2_seconds": "switching_service_detailed_stage2_seconds",
            "factorization_seconds": (
                "switching_service_factorization_seconds"
            ),
            "actual_hbf_validation_seconds": (
                "switching_service_actual_hbf_validation_seconds"
            ),
            "queue_arrival_service_drop_seconds": (
                "switching_service_queue_arrival_service_drop_seconds"
            ),
            "reward_contribution_seconds": (
                "switching_service_reward_contribution_seconds"
            ),
            "hbf_orchestration_seconds": (
                "switching_service_hbf_orchestration_seconds"
            ),
        }
        child_total = 0.0
        for source, destination in mapping.items():
            value = max(float(children.get(source, 0.0)), 0.0)
            runtime[destination] += value
            child_total += value
        orchestration = max(float(parent_seconds) - child_total, 0.0)
        runtime["switching_service_detailed_orchestration_seconds"] += (
            orchestration
        )
        runtime["switching_service_detailed_unattributed_seconds"] += max(
            float(parent_seconds) - child_total - orchestration,
            0.0,
        )

    def _accumulate_reduced_fd_microprofile(self, result: FDResult) -> None:
        if not getattr(self, "_runtime_reduced_fd_profile_enabled", False):
            return
        audit = result.audit or {}
        profile = audit.get("runtime_microprofile", {})
        if not isinstance(profile, dict):
            return
        runtime = getattr(self, "last_runtime_breakdown", None)
        if not isinstance(runtime, dict):
            return
        mapping = {
            "matrix_tensor_assembly_seconds": (
                "reduced_fd_matrix_tensor_assembly_seconds"
            ),
            "decomposition_factorization_seconds": (
                "reduced_fd_decomposition_factorization_seconds"
            ),
            "per_rb_solve_search_seconds": (
                "reduced_fd_per_rb_solve_search_seconds"
            ),
            "candidate_scoring_seconds": (
                "reduced_fd_candidate_scoring_seconds"
            ),
            "reconstruction_postcheck_seconds": (
                "reduced_fd_reconstruction_postcheck_seconds"
            ),
            "python_orchestration_allocation_seconds": (
                "reduced_fd_python_orchestration_allocation_seconds"
            ),
            "unattributed_seconds": "reduced_fd_unattributed_seconds",
        }
        for source, destination in mapping.items():
            runtime[destination] += max(float(profile.get(source, 0.0)), 0.0)
        detail = profile.get("exclusive_detail", {})
        if not isinstance(detail, dict):
            return
        detail_mapping = {
            "input_validation_seconds": (
                "reduced_fd_input_validation_seconds"
            ),
            "tensor_matrix_preparation_seconds": (
                "reduced_fd_tensor_matrix_preparation_seconds"
            ),
            "cvxpy_expression_problem_construction_seconds": (
                "reduced_fd_cvxpy_expression_problem_construction_seconds"
            ),
            "canonicalization_get_problem_data_seconds": (
                "reduced_fd_canonicalization_get_problem_data_seconds"
            ),
            "result_extraction_seconds": (
                "reduced_fd_result_extraction_seconds"
            ),
            "covariance_assembly_seconds": (
                "reduced_fd_covariance_assembly_seconds"
            ),
            "validation_audit_seconds": (
                "reduced_fd_validation_audit_seconds"
            ),
            "python_orchestration_allocation_seconds": (
                "reduced_fd_detailed_python_orchestration_seconds"
            ),
            "unattributed_seconds": (
                "reduced_fd_detailed_unattributed_seconds"
            ),
        }
        for source, destination in detail_mapping.items():
            runtime[destination] += max(
                float(detail.get(source, 0.0)),
                0.0,
            )

    def _solve_fd(self, channel, schedule):
        return self._solve_fd_with_config(channel, schedule, self.config)

    def _solve_fd_with_config(self, channel, schedule, config):
        if self.fd_backend == "sdp":
            result = solve_fd_sdp(
                channel,
                schedule,
                config,
                gamma_min=self.gamma_min,
                solver_kwargs=self.solver_kwargs,
            )
        elif self.fd_backend == "large_array":
            result = solve_fd_large_array(
                channel,
                schedule,
                config,
                gamma_min=self.gamma_min,
            )
        else:
            result = solve_fd_reduced_sdp(
                channel,
                schedule,
                config,
                gamma_min=self.gamma_min,
            )
        self._accumulate_reduced_fd_microprofile(result)
        return result

    def _comm_scatterer_positions(self) -> np.ndarray | None:
        if self.scatterer_positions_comm is not None:
            return self.scatterer_positions_comm
        if self.comm_scatterer_indices.shape[1] == 0:
            return None
        return self.scene_scatterer_positions[self.comm_scatterer_indices]

    def _sensing_scatterer_positions(self) -> np.ndarray | None:
        if self.scatterer_positions_sensing is not None:
            return self.scatterer_positions_sensing
        if self.sensing_scatterer_indices.shape[1] == 0:
            return None
        return self.scene_scatterer_positions[self.sensing_scatterer_indices]

    def _comm_scatterer_gains(self) -> np.ndarray | None:
        if self.comm_scatterer_indices.shape[1] == 0:
            return None
        return self.scene_scatterer_coefficients[self.comm_scatterer_indices]

    def _sensing_scatterer_gains(self) -> np.ndarray | None:
        if self.sensing_scatterer_indices.shape[1] == 0:
            return None
        return self.scene_scatterer_coefficients[self.sensing_scatterer_indices]

    def _advance_mobility(self, delta_seconds: float) -> None:
        delta = float(delta_seconds)
        if delta <= 0.0:
            return
        if np.any(self.user_velocities):
            self.user_positions = self.user_positions + delta * self.user_velocities
        if np.any(self.object_velocities):
            self.object_positions = (
                self.object_positions + delta * self.object_velocities
            )
        self.mobility_elapsed_time += delta


def _default_positions(
    count: int, *, offset_y: float, start_x: float = 8.0
) -> np.ndarray:
    positions = np.zeros((count, 3), dtype=float)
    for idx in range(count):
        positions[idx] = [start_x + 2.5 * idx, offset_y * ((-1) ** idx), 0.5]
    return positions


def _position_matrix(name: str, value: np.ndarray, count: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (count, 3):
        raise ValueError(f"{name} must have shape ({count}, 3)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite coordinates")
    return arr.copy()


def _velocity_matrix(
    name: str, value: np.ndarray | None, count: int
) -> np.ndarray:
    if value is None:
        return np.zeros((count, 3), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.shape != (count, 3):
        raise ValueError(f"{name} must have shape ({count}, 3)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr.copy()


def _hbf_runtime_components(audit: dict[str, Any]) -> dict[str, float]:
    stage1 = float(audit.get("stage1_solve_time_seconds") or 0.0)
    phase1 = float(
        sum(
            float(row.get("runtime_s") or 0.0)
            for row in (audit.get("phase1_attempts") or [])
        )
    )
    stage2a = float(audit.get("stage2a_runtime") or 0.0)
    attempts = audit.get("stage2_candidate_attempts") or []
    stage2b = (
        float(sum(float(row.get("runtime_s") or 0.0) for row in attempts))
        if attempts
        else float(
            audit.get("stage2b_runtime")
            or audit.get("stage2_solve_time")
            or 0.0
        )
    )
    stage2 = stage2a + stage2b
    primary = stage2a + sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if str(row.get("attempt_name", "")) == "primary"
    )
    cold_retry = sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if "cold_primary" in str(row.get("attempt_name", ""))
    )
    fallback = sum(
        float(row.get("runtime_s") or 0.0)
        for row in attempts
        if "fallback" in str(row.get("attempt_name", ""))
    )
    return {
        "phase1_1a_seconds": phase1,
        "m4_stage1_seconds": stage1,
        "m4_stage2_seconds": stage2,
        "m4_stage2_primary_seconds": primary,
        "m4_stage2_cold_retry_seconds": cold_retry,
        "m4_stage2_fallback_seconds": fallback,
        "m4_total_solver_seconds": stage1 + stage2,
        "rate_domain_checks_seconds": float(
            audit.get("rate_domain_checks_seconds") or 0.0
        ),
        "psd_postcheck_repair_seconds": float(
            audit.get("psd_postcheck_repair_seconds") or 0.0
        ),
        "hbf_factorization_seconds": float(
            audit.get("hbf_factorization_seconds") or 0.0
        ),
        "actual_hbf_metric_seconds": float(
            audit.get("actual_hbf_metric_seconds") or 0.0
        ),
    }


def _scene_positions(
    config: SystemConfig,
    value: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if config.num_scene_scatterers == 0:
        return np.zeros((0, 3), dtype=float)
    if value is not None:
        arr = np.asarray(value, dtype=float)
        if arr.shape != (config.num_scene_scatterers, 3):
            raise ValueError("scene_scatterer_positions has an invalid shape")
        return arr.copy()
    ranges = rng.uniform(
        min(config.user_range_min_m, config.object_range_min_m),
        max(config.user_range_max_m, config.object_range_max_m),
        size=config.num_scene_scatterers,
    )
    cross = rng.uniform(
        config.cross_range_min_m,
        config.cross_range_max_m,
        size=config.num_scene_scatterers,
    )
    heights = rng.uniform(
        config.height_min_m,
        config.height_max_m,
        size=config.num_scene_scatterers,
    )
    return np.column_stack([ranges, cross, heights])


def _array_hash(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    return str(hash(arr.tobytes()))


def _stable_array_hash(*values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in values:
        arr = np.ascontiguousarray(np.asarray(value))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _scene_coefficients(
    config: SystemConfig,
    value: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if config.num_scene_scatterers == 0:
        return np.zeros(0, dtype=complex)
    if value is not None:
        arr = np.asarray(value, dtype=complex)
        if arr.shape != (config.num_scene_scatterers,):
            raise ValueError("scene_scatterer_coefficients has an invalid shape")
        return arr.copy()
    amplitude = 0.25 / np.sqrt(max(config.comm_paths_per_link - 1, 1))
    if config.path_gain_mode == "deterministic":
        phases = np.linspace(0.0, 2.0 * np.pi, config.num_scene_scatterers, endpoint=False)
    else:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=config.num_scene_scatterers)
    return amplitude * np.exp(1j * phases)


def _scatterer_index_matrix(
    name: str,
    value: np.ndarray | None,
    rows: int,
    cols: int,
    config: SystemConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    if cols == 0 or config.num_scene_scatterers == 0:
        return np.zeros((rows, 0), dtype=np.int64)
    if value is not None:
        arr = np.asarray(value, dtype=np.int64)
        if arr.shape != (rows, cols):
            raise ValueError(f"{name} has an invalid shape")
        if np.any(arr < 0) or np.any(arr >= config.num_scene_scatterers):
            raise ValueError(f"{name} contains out-of-range indices")
        return arr.copy()
    replace = cols > config.num_scene_scatterers
    matrix = np.zeros((rows, cols), dtype=np.int64)
    for row in range(rows):
        matrix[row] = rng.choice(config.num_scene_scatterers, size=cols, replace=replace)
    return matrix
