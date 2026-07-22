from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RateDomainTolerances:
    """Numerical tolerances for theoretically real, nonnegative powers."""

    nonnegative_absolute: float = 1.0e-14
    nonnegative_relative: float = 1.0e-10
    imaginary_absolute: float = 1.0e-14
    imaginary_relative: float = 1.0e-10
    scale_floor: float = 1.0e-15

    def __post_init__(self) -> None:
        for name in (
            "nonnegative_absolute",
            "nonnegative_relative",
            "imaginary_absolute",
            "imaginary_relative",
            "scale_floor",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class RateDomainResult:
    useful_signal: np.ndarray
    communication_interference: np.ndarray
    sensing_interference: np.ndarray
    denominator: np.ndarray
    sinr: np.ndarray
    log2_argument: np.ndarray
    rate_per_pair_bps: np.ndarray
    rate_per_user_bps: np.ndarray
    valid_by_pair: np.ndarray
    rate_domain_finite: bool
    rate_domain_positive_denominator: bool
    rate_domain_log2_argument_valid: bool
    rate_finite: bool
    valid: bool
    tiny_nonnegative_residue_repaired: bool
    first_failure: dict[str, Any] | None
    rows: list[dict[str, Any]]
    runtime_seconds: float

    def audit(self) -> dict[str, Any]:
        return {
            "rate_domain_finite": self.rate_domain_finite,
            "rate_domain_positive_denominator": (
                self.rate_domain_positive_denominator
            ),
            "rate_domain_log2_argument_valid": (
                self.rate_domain_log2_argument_valid
            ),
            "rate_finite": self.rate_finite,
            "rate_domain_valid": self.valid,
            "tiny_nonnegative_residue_repaired": (
                self.tiny_nonnegative_residue_repaired
            ),
            "rate_domain_first_failure": self.first_failure,
            "rate_domain_diagnostics_by_pair": self.rows,
            "rate_domain_checks_seconds": self.runtime_seconds,
        }


def evaluate_rate_domain(
    useful_signal: Any,
    communication_interference: Any,
    sensing_interference: Any,
    noise_power: Any,
    scheduled: Any,
    bandwidth_hz: float,
    *,
    tolerances: RateDomainTolerances | None = None,
    quadratic_scale: Any | None = None,
) -> RateDomainResult:
    """Validate scheduled-pair powers and compute rates without unsafe clipping.

    Inputs use the physical ``[num_rb, num_users]`` layout. A negative
    theoretically nonnegative quadratic form is repaired only when it is within
    the explicit absolute-plus-relative tolerance. Invalid pairs remain NaN and
    never reach ``log2``.
    """

    started = time.perf_counter()
    tolerance = tolerances or RateDomainTolerances()
    useful_raw = np.asarray(useful_signal, dtype=complex)
    comm_raw = np.asarray(communication_interference, dtype=complex)
    sensing_raw = np.asarray(sensing_interference, dtype=complex)
    mask = np.asarray(scheduled, dtype=bool)
    if useful_raw.shape != mask.shape:
        raise ValueError("useful_signal and scheduled must have the same shape")
    for name, value in (
        ("communication_interference", comm_raw),
        ("sensing_interference", sensing_raw),
    ):
        if value.shape != mask.shape:
            raise ValueError(f"{name} must have shape {mask.shape}")
    bandwidth = float(bandwidth_hz)
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth_hz must be finite and strictly positive")
    noise = _broadcast_noise(noise_power, mask.shape)
    supplied_scale = (
        None
        if quadratic_scale is None
        else np.broadcast_to(np.asarray(quadratic_scale, dtype=float), mask.shape)
    )

    useful = np.zeros(mask.shape, dtype=float)
    comm = np.zeros(mask.shape, dtype=float)
    sensing = np.zeros(mask.shape, dtype=float)
    denominator = np.zeros(mask.shape, dtype=float)
    sinr = np.zeros(mask.shape, dtype=float)
    log2_argument = np.ones(mask.shape, dtype=float)
    rate = np.zeros(mask.shape, dtype=float)
    valid_by_pair = np.logical_not(mask)
    rows: list[dict[str, Any]] = []
    first_failure: dict[str, Any] | None = None
    finite_everywhere = True
    positive_denominator_everywhere = True
    valid_log2_everywhere = True
    finite_rate_everywhere = True
    any_repair = False

    for rb_index, user_index in np.argwhere(mask):
        rb = int(rb_index)
        user = int(user_index)
        original = {
            "useful_signal": useful_raw[rb, user],
            "communication_interference": comm_raw[rb, user],
            "sensing_interference": sensing_raw[rb, user],
            "noise": complex(noise[rb, user]),
        }
        natural_scale = max(
            *(abs(value) for value in original.values()),
            float(tolerance.scale_floor),
        )
        scale = (
            natural_scale
            if supplied_scale is None
            else max(
                natural_scale,
                abs(float(supplied_scale[rb, user])),
                float(tolerance.scale_floor),
            )
        )
        nonnegative_epsilon = (
            float(tolerance.nonnegative_absolute)
            + float(tolerance.nonnegative_relative) * scale
        )
        imaginary_epsilon = (
            float(tolerance.imaginary_absolute)
            + float(tolerance.imaginary_relative) * scale
        )
        row: dict[str, Any] = {
            "rb_index": rb,
            "user_index": user,
            "quadratic_scale": scale,
            "nonnegative_tolerance": nonnegative_epsilon,
            "imaginary_tolerance": imaginary_epsilon,
            "useful_signal_original_real": float(np.real(original["useful_signal"])),
            "useful_signal_original_imag": float(np.imag(original["useful_signal"])),
            "communication_interference_original_real": float(
                np.real(original["communication_interference"])
            ),
            "communication_interference_original_imag": float(
                np.imag(original["communication_interference"])
            ),
            "sensing_interference_original_real": float(
                np.real(original["sensing_interference"])
            ),
            "sensing_interference_original_imag": float(
                np.imag(original["sensing_interference"])
            ),
            "noise_w": float(noise[rb, user]),
            "tiny_nonnegative_residue_repaired": False,
            "repaired_fields": [],
        }
        failure = _input_failure(original, imaginary_epsilon)
        if failure is not None:
            finite_everywhere = finite_everywhere and failure != "nonfinite_input"
            row.update(_failed_row(failure))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue

        repaired_values: dict[str, float] = {}
        material_failure = ""
        for name in (
            "useful_signal",
            "communication_interference",
            "sensing_interference",
        ):
            value = float(np.real(original[name]))
            if value < -nonnegative_epsilon:
                material_failure = f"material_negative_{name}"
                break
            if value < 0.0:
                repaired_values[name] = 0.0
                row["repaired_fields"].append(name)
            else:
                repaired_values[name] = value
        if material_failure:
            row.update(_failed_row(material_failure))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue

        pair_repaired = bool(row["repaired_fields"])
        row["tiny_nonnegative_residue_repaired"] = pair_repaired
        any_repair = any_repair or pair_repaired
        useful[rb, user] = repaired_values["useful_signal"]
        comm[rb, user] = repaired_values["communication_interference"]
        sensing[rb, user] = repaired_values["sensing_interference"]
        denominator[rb, user] = (
            comm[rb, user] + sensing[rb, user] + noise[rb, user]
        )
        if not np.isfinite(denominator[rb, user]):
            finite_everywhere = False
            row.update(_failed_row("nonfinite_denominator"))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue
        if denominator[rb, user] <= 0.0:
            positive_denominator_everywhere = False
            row.update(_failed_row("nonpositive_denominator"))
            row["denominator_w"] = float(denominator[rb, user])
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue
        sinr[rb, user] = useful[rb, user] / denominator[rb, user]
        if not np.isfinite(sinr[rb, user]):
            finite_everywhere = False
            row.update(_failed_row("nonfinite_sinr"))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue
        log2_argument[rb, user] = 1.0 + sinr[rb, user]
        if (
            not np.isfinite(log2_argument[rb, user])
            or log2_argument[rb, user] <= 0.0
        ):
            valid_log2_everywhere = False
            row.update(_failed_row("invalid_log2_argument"))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue
        rate[rb, user] = bandwidth * np.log2(log2_argument[rb, user])
        if not np.isfinite(rate[rb, user]):
            finite_rate_everywhere = False
            row.update(_failed_row("nonfinite_rate"))
            rows.append(row)
            first_failure = first_failure or dict(row)
            continue
        valid_by_pair[rb, user] = True
        row.update(
            {
                "useful_signal_repaired_w": float(useful[rb, user]),
                "communication_interference_repaired_w": float(comm[rb, user]),
                "sensing_interference_repaired_w": float(sensing[rb, user]),
                "denominator_w": float(denominator[rb, user]),
                "sinr": float(sinr[rb, user]),
                "log2_argument": float(log2_argument[rb, user]),
                "rate_bps": float(rate[rb, user]),
                "rate_domain_finite": True,
                "rate_domain_positive_denominator": True,
                "rate_domain_log2_argument_valid": True,
                "rate_finite": True,
                "valid": True,
                "failure_reason": "",
            }
        )
        rows.append(row)

    valid = bool(np.all(valid_by_pair[mask])) if np.any(mask) else True
    return RateDomainResult(
        useful_signal=useful,
        communication_interference=comm,
        sensing_interference=sensing,
        denominator=denominator,
        sinr=sinr,
        log2_argument=log2_argument,
        rate_per_pair_bps=rate,
        rate_per_user_bps=np.sum(rate, axis=0),
        valid_by_pair=valid_by_pair,
        rate_domain_finite=bool(finite_everywhere),
        rate_domain_positive_denominator=bool(positive_denominator_everywhere),
        rate_domain_log2_argument_valid=bool(valid_log2_everywhere),
        rate_finite=bool(finite_rate_everywhere),
        valid=valid,
        tiny_nonnegative_residue_repaired=any_repair,
        first_failure=first_failure,
        rows=rows,
        runtime_seconds=float(time.perf_counter() - started),
    )


def evaluate_sinr_rate_domain(
    sinr: Any,
    scheduled: Any,
    bandwidth_hz: float,
) -> RateDomainResult:
    """Use the shared gate for a prevalidated SINR table."""

    values = np.asarray(sinr, dtype=float)
    mask = np.asarray(scheduled, dtype=bool)
    if values.shape != mask.shape:
        raise ValueError("sinr and scheduled must have the same shape")
    zeros = np.zeros_like(values)
    ones = np.ones_like(values)
    # useful / denominator exactly reconstructs the provided SINR while still
    # applying all finite, denominator, argument, and rate gates.
    return evaluate_rate_domain(
        values,
        zeros,
        zeros,
        ones,
        mask,
        bandwidth_hz,
    )


def _broadcast_noise(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    noise = np.asarray(value, dtype=float)
    if noise.shape == (shape[1],):
        noise = np.broadcast_to(noise[None, :], shape)
    else:
        noise = np.broadcast_to(noise, shape)
    return np.asarray(noise, dtype=float)


def _input_failure(values: dict[str, complex], imaginary_tolerance: float) -> str | None:
    if not all(np.isfinite(value) for value in values.values()):
        return "nonfinite_input"
    if any(abs(float(np.imag(value))) > imaginary_tolerance for value in values.values()):
        return "material_imaginary_residual"
    if float(np.real(values["noise"])) < 0.0:
        return "material_negative_noise"
    return None


def _failed_row(reason: str) -> dict[str, Any]:
    finite = not reason.startswith("nonfinite")
    return {
        "rate_domain_finite": finite,
        "rate_domain_positive_denominator": reason != "nonpositive_denominator",
        "rate_domain_log2_argument_valid": reason != "invalid_log2_argument",
        "rate_finite": False,
        "valid": False,
        "failure_reason": reason,
    }
