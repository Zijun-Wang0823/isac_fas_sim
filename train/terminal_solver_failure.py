from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import re
from typing import Any, Iterable

import numpy as np


NORMAL_HBF_SUCCESS = "normal_hbf_success"
SOLVER_FAILURE_TERMINAL = "solver_failure_terminal"
TERMINAL_SOLVER_FAILURE_SCHEMA = "solver_failure_terminal_v1"
TERMINAL_SOLVER_FAILURE_PENALTY = -0.10
KNOWN_CVXPY_INACCURATE_TEXT = (
    "solution may be inaccurate. try another solver, adjusting the solver "
    "settings, or solve with verbose=true for more information."
)
FATAL_WARNING_PATTERNS = (
    "invalid log2",
    "invalid value",
    "overflow",
    "divide by zero",
    "divide-by-zero",
    "nonfinite",
    "non-finite",
    "domain error",
)
TERMINALIZABLE_FAILURE_TOKENS = (
    "exception",
    "svd",
    "psd",
    "physical_power",
    "power",
    "qos",
    "gamma",
    "rate",
    "factorization",
    "candidate_failed",
    "failed_postchecks",
    "null hbf utility",
)
INELIGIBLE_FAILURE_TOKENS = (
    "shape",
    "dimension",
    "index",
    "serialization",
    "checkpoint",
    "provenance",
    "hash mismatch",
    "corrupt",
)


@dataclass(frozen=True)
class TerminalSolverFailureContract:
    penalty: float = TERMINAL_SOLVER_FAILURE_PENALTY
    schema_version: str = TERMINAL_SOLVER_FAILURE_SCHEMA

    def __post_init__(self) -> None:
        if not np.isfinite(float(self.penalty)):
            raise ValueError("terminal solver-failure penalty must be finite")
        if float(self.penalty) != TERMINAL_SOLVER_FAILURE_PENALTY:
            raise ValueError("terminal solver-failure smoke penalty must remain -0.10")
        if self.schema_version != TERMINAL_SOLVER_FAILURE_SCHEMA:
            raise ValueError("unexpected terminal solver-failure schema")


def compose_terminal_solver_failure_return(
    valid_interval_rewards: Iterable[float],
    *,
    failed_interval_index: int,
    gamma_fast: float,
    penalty: float = TERMINAL_SOLVER_FAILURE_PENALTY,
) -> float:
    rewards = [float(value) for value in valid_interval_rewards]
    failed = int(failed_interval_index)
    gamma = float(gamma_fast)
    terminal_penalty = float(penalty)
    if failed < 0 or len(rewards) != failed:
        raise ValueError(
            "valid rewards must contain exactly the intervals before failure"
        )
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma_fast must be in [0, 1]")
    values = np.asarray([*rewards, terminal_penalty], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("terminal-return inputs must be finite")
    result = sum((gamma**index) * value for index, value in enumerate(rewards))
    result += (gamma**failed) * terminal_penalty
    if not np.isfinite(result):
        raise FloatingPointError("terminal solver-failure return is nonfinite")
    return float(result)


def audit_terminal_solver_failure_eligibility(
    records: list[dict[str, Any]],
    solver_records: list[dict[str, Any]],
    warning_records: list[dict[str, Any]],
    *,
    config: Any,
    exception: BaseException | None,
) -> dict[str, Any]:
    failed_interval_index = first_failed_hbf_interval(records)
    failed_record = (
        None
        if failed_interval_index is None
        else records[failed_interval_index]
    )
    audit = _hbf_audit(failed_record)
    candidate_attempts = list(audit.get("stage2_candidate_attempts", []))
    failed_solver_records = (
        []
        if failed_interval_index is None
        else [
            row
            for row in solver_records
            if int(row.get("fast_interval", -1)) == failed_interval_index
            and str(row.get("phase", "")) == "stage2"
        ]
    )
    candidate_names = [
        str(row.get("attempt_name", "")) for row in candidate_attempts
    ]
    solver_names = [
        str(row.get("attempt_identifier", "")) for row in failed_solver_records
    ]
    failure_text = " ".join(
        [
            "" if exception is None else type(exception).__name__,
            "" if exception is None else str(exception),
            str(audit.get("failure_reason", "")),
            str(audit.get("stage2_status", "")),
            *[
                str(row.get("candidate_failure_reason", ""))
                for row in candidate_attempts
            ],
            *[
                str(row.get("exception_message", ""))
                for row in failed_solver_records
            ],
        ]
    ).lower()

    prefix = (
        []
        if failed_interval_index is None
        else records[:failed_interval_index]
    )
    input_arrays = _solver_input_arrays(failed_record)
    hermitian_arrays = [
        value
        for label, value in input_arrays
        if _is_covariance_label(label, value)
    ]
    hashes = (
        []
        if failed_record is None
        else [
            failed_record.get("physical_state_hash"),
            failed_record.get("placement_hash"),
            failed_record.get("channel_hash"),
            failed_record.get("schedule_hash"),
        ]
    )
    warnings_known = all(
        _warning_is_known_and_nonfatal(row) for row in warning_records
    )
    no_candidate_passed = bool(candidate_attempts) and not any(
        bool(row.get("candidate_passed_all_postchecks"))
        or str(row.get("candidate_acceptance_status", "")).endswith(
            "_candidate_passed"
        )
        for row in candidate_attempts
    )
    exact_attempt_mapping = bool(candidate_names) and (
        candidate_names == solver_names
    )
    solver_path_exhausted = bool(
        exact_attempt_mapping
        and failed_solver_records
        and str(audit.get("fallback_status", "")).lower()
        not in {"", "not_run"}
        and (
            bool(audit.get("fallback_used"))
            or len(candidate_attempts) == 1
        )
    )
    checks = {
        "records_present": bool(records),
        "failed_interval_identified": failed_interval_index is not None,
        "valid_prefix_intervals_authoritative": all(
            normal_hbf_record_is_authoritative(row) for row in prefix
        ),
        "solver_inputs_present": bool(input_arrays),
        "solver_inputs_finite": bool(input_arrays)
        and all(np.all(np.isfinite(value)) for _, value in input_arrays),
        "required_hermitian_matrices_valid": all(
            _hermitian_residual(value) <= 1.0e-8
            for value in hermitian_arrays
        ),
        "configuration_valid": _configuration_is_valid(config),
        "channel_and_schedule_valid": _channel_and_schedule_are_valid(
            failed_record, config
        ),
        "state_hashes_valid": len(hashes) == 4
        and all(_is_sha256(value) for value in hashes),
        "no_ineligible_invariant_failure": not any(
            token in failure_text for token in INELIGIBLE_FAILURE_TOKENS
        ),
        "permitted_solver_sequence_exhausted": solver_path_exhausted,
        "no_candidate_passed_hard_postchecks": no_candidate_passed,
        "terminalizable_failure_reason": any(
            token in failure_text for token in TERMINALIZABLE_FAILURE_TOKENS
        ),
        "failed_interval_not_authoritative": bool(
            audit
            and audit.get("hard_postchecks_all_passed") is False
            and audit.get("actual_hbf_reward_authority_confirmed") is False
        ),
        "warning_categories_known": warnings_known,
        "solver_attempt_audit_exactly_mapped": exact_attempt_mapping,
    }
    valid_rewards = [
        float(row["fast_reward"]) for row in prefix
    ] if all(
        np.isfinite(float(row.get("fast_reward", np.nan))) for row in prefix
    ) else []
    return {
        "schema_version": TERMINAL_SOLVER_FAILURE_SCHEMA,
        "eligible": all(checks.values()),
        "checks": checks,
        "failed_interval_index": failed_interval_index,
        "requested_solver_attempt_identifiers": candidate_names,
        "observed_solver_attempt_identifiers": solver_names,
        "solver_attempts_used": len(failed_solver_records),
        "valid_pre_failure_rewards": valid_rewards,
        "failure_text": normalize_text(failure_text),
        "failed_hbf_status": (
            None
            if failed_record is None
            else getattr(
                failed_record["realized_gap"].hbf_result,
                "status",
                None,
            )
        ),
        "failed_stage2_status": audit.get("stage2_status"),
        "failed_candidate_reason": audit.get("failure_reason"),
        "failed_interval_audit": copy.deepcopy(audit),
        "solver_calls_added_by_terminal_contract": 0,
    }


def first_failed_hbf_interval(
    records: list[dict[str, Any]],
) -> int | None:
    for index, record in enumerate(records):
        if not normal_hbf_record_is_authoritative(record):
            return index
    return None


def normal_hbf_record_is_authoritative(record: dict[str, Any]) -> bool:
    audit = _hbf_audit(record)
    realized = record.get("realized_gap")
    result = None if realized is None else realized.hbf_result
    return bool(
        result is not None
        and str(getattr(result, "status", "")).lower() == "ok"
        and audit.get("hard_postchecks_all_passed") is True
        and audit.get("factorization_valid") is True
        and audit.get("actual_hbf_reward_authority_confirmed") is True
        and audit.get("finite_metrics") is True
        and audit.get("physical_power_budget_valid") is True
        and audit.get("factorized_hbf_gamma_fraction") == 1.0
        and audit.get("active_user_rate_target_fraction") == 1.0
    )


def validate_terminal_transition(transition: dict[str, Any]) -> None:
    if transition.get("outcome_type") != SOLVER_FAILURE_TERMINAL:
        raise ValueError("transition is not a terminal solver failure")
    if transition.get("terminal_transition_schema") != TERMINAL_SOLVER_FAILURE_SCHEMA:
        raise ValueError("terminal transition schema is missing or invalid")
    if transition.get("terminated") is not True:
        raise ValueError("terminal solver failure must set terminated")
    if bool(transition.get("truncated")):
        raise ValueError("terminal solver failure cannot also be truncated")
    if float(transition.get("next_value_estimate", np.nan)) != 0.0:
        raise ValueError("terminal solver failure must use zero next value")
    if float(transition.get("bootstrap_value", np.nan)) != 0.0:
        raise ValueError("terminal solver failure must use zero bootstrap")
    if float(transition.get("discount_to_next_value", np.nan)) != 0.0:
        raise ValueError("terminal solver failure must use zero next discount")
    if transition.get("actual_hbf_metric_available") is not False:
        raise ValueError("terminal solver failure cannot expose an HBF metric")
    if transition.get("actual_hbf_reward_authority_confirmed") is not False:
        raise ValueError("terminal solver failure cannot claim HBF authority")
    if transition.get("invalid_candidate_executed") is not False:
        raise ValueError("terminal solver failure cannot execute an invalid candidate")
    if int(transition.get("solver_calls_added_by_terminal_contract", -1)) != 0:
        raise ValueError("terminal solver-failure contract added a solver call")
    if not np.isfinite(float(transition.get("reward", np.nan))):
        raise ValueError("terminal solver-failure reward must be finite")


def reset_environment_after_terminal_failure(
    env: Any,
    pre_action_snapshot: dict[str, Any],
    *,
    state_hash_fn,
) -> dict[str, Any]:
    expected_hash = str(state_hash_fn(pre_action_snapshot))
    env.restore_full_snapshot(copy.deepcopy(pre_action_snapshot))
    restored = env.get_full_snapshot()
    restored_hash = str(state_hash_fn(restored))
    if restored_hash != expected_hash:
        raise RuntimeError("terminal reset state does not match pre-action state")
    return {
        "reset_state_hash": restored_hash,
        "pre_action_state_hash": expected_hash,
        "reset_matches_pre_action_state": True,
    }


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def _warning_is_known_and_nonfatal(record: dict[str, Any]) -> bool:
    normalized = normalize_text(record.get("message", ""))
    if any(token in normalized for token in FATAL_WARNING_PATTERNS):
        return False
    return normalized == KNOWN_CVXPY_INACCURATE_TEXT


def _hbf_audit(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {}
    realized = record.get("realized_gap")
    result = None if realized is None else realized.hbf_result
    return {} if result is None else dict(result.audit or {})


def _solver_input_arrays(
    record: dict[str, Any] | None,
) -> list[tuple[str, np.ndarray]]:
    if not record:
        return []
    arrays: list[tuple[str, np.ndarray]] = []
    channel = record.get("channel")
    if channel is not None:
        for name in ("h", "a", "H", "A"):
            value = getattr(channel, name, None)
            if value is not None:
                arrays.append((f"channel.{name}", np.asarray(value)))
    schedule = record.get("schedule")
    if schedule is not None:
        arrays.extend(
            [
                ("schedule.M_c", np.asarray(schedule.M_c)),
                ("schedule.M_s", np.asarray(schedule.M_s)),
            ]
        )
    fd_result = record.get("fd_result")
    if fd_result is not None:
        for name in ("C", "S", "xi", "C_tilde", "S_tilde", "reduced_bases"):
            arrays.extend(
                _flatten_numeric_arrays(
                    getattr(fd_result, name, None),
                    prefix=f"fd_result.{name}",
                )
            )
    return arrays


def _flatten_numeric_arrays(
    value: Any,
    *,
    prefix: str,
) -> list[tuple[str, np.ndarray]]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biufc":
            return [(prefix, np.asarray(value))]
        return []
    if isinstance(value, (list, tuple)):
        rows: list[tuple[str, np.ndarray]] = []
        for index, item in enumerate(value):
            rows.extend(
                _flatten_numeric_arrays(item, prefix=f"{prefix}[{index}]")
            )
        return rows
    if isinstance(value, dict):
        rows = []
        for key, item in value.items():
            rows.extend(
                _flatten_numeric_arrays(item, prefix=f"{prefix}.{key}")
            )
        return rows
    return []


def _is_covariance_label(label: str, value: np.ndarray) -> bool:
    if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
        return False
    return any(
        token in label
        for token in (".C", ".S", ".H", ".A", "C_tilde", "S_tilde")
    )


def _hermitian_residual(value: np.ndarray) -> float:
    matrix = np.asarray(value)
    difference = matrix - np.swapaxes(matrix.conjugate(), -1, -2)
    return float(np.max(np.abs(difference), initial=0.0))


def _configuration_is_valid(config: Any) -> bool:
    try:
        copy.deepcopy(config).__post_init__()
    except Exception:
        return False
    return True


def _channel_and_schedule_are_valid(
    record: dict[str, Any] | None,
    config: Any,
) -> bool:
    if not record:
        return False
    channel = record.get("channel")
    schedule = record.get("schedule")
    if channel is None or schedule is None:
        return False
    try:
        channel.validate(
            config,
            num_available_elements=int(np.asarray(channel.h).shape[-1]),
        )
        schedule.validate(config)
    except Exception:
        return False
    return True


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    if len(text) != hashlib.sha256().digest_size * 2:
        return False
    return all(character in "0123456789abcdef" for character in text.lower())
