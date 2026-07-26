from __future__ import annotations

import contextvars
import copy
import math
import time
from collections.abc import Mapping
from typing import Any
import warnings


_ACTIVE_COLLECTOR: contextvars.ContextVar[
    SolverAdvisoryCollector | None
] = contextvars.ContextVar("active_solver_advisory_collector", default=None)
_ACTIVE_CONTEXT: contextvars.ContextVar[dict[str, Any]] = (
    contextvars.ContextVar("active_solver_advisory_context", default={})
)


class SolverAdvisoryCollector:
    """Task-scoped exact warning records for existing solver calls."""

    def __init__(self, **context: Any) -> None:
        self.context = copy.deepcopy(context)
        self.records: list[dict[str, Any]] = []
        self._collector_token = None
        self._context_token = None

    def __enter__(self) -> SolverAdvisoryCollector:
        self._collector_token = _ACTIVE_COLLECTOR.set(self)
        self._context_token = _ACTIVE_CONTEXT.set(copy.deepcopy(self.context))
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._context_token is not None:
            _ACTIVE_CONTEXT.reset(self._context_token)
        if self._collector_token is not None:
            _ACTIVE_COLLECTOR.reset(self._collector_token)


def set_solver_advisory_context(**values: Any) -> None:
    """Update metadata attached to subsequent solves in the active task."""

    if _ACTIVE_COLLECTOR.get() is None:
        return
    context = copy.deepcopy(_ACTIVE_CONTEXT.get())
    context.update(copy.deepcopy(values))
    _ACTIVE_CONTEXT.set(context)


def solver_advisory_context_snapshot() -> dict[str, Any]:
    """Return the active solve context for read-only diagnostic instrumentation."""

    return copy.deepcopy(_ACTIVE_CONTEXT.get())


def _native_solver_field(
    stats: Any,
    names: tuple[str, ...],
) -> float | str:
    if stats is None:
        return "NOT_EXPOSED"
    extra_stats = getattr(stats, "extra_stats", None)
    containers = (
        extra_stats,
        None if extra_stats is None else getattr(extra_stats, "info", None),
        stats,
    )
    for container in containers:
        if container is None:
            continue
        for name in names:
            if isinstance(container, Mapping):
                value = container.get(name)
            else:
                value = getattr(container, name, None)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            return numeric if math.isfinite(numeric) else str(value)
    return "NOT_EXPOSED"


def _native_solver_status(stats: Any) -> str:
    if stats is None:
        return "NOT_EXPOSED"
    extra_stats = getattr(stats, "extra_stats", None)
    containers = (
        extra_stats,
        None if extra_stats is None else getattr(extra_stats, "info", None),
    )
    for container in containers:
        if container is None:
            continue
        if isinstance(container, Mapping):
            value = container.get("status")
        else:
            value = getattr(container, "status", None)
        if value is not None:
            return str(value)
    return "NOT_EXPOSED"


def solver_native_diagnostics(stats: Any) -> dict[str, float | str]:
    """Return solver-reported residuals without deriving replacement values."""

    return {
        "primal_residual": _native_solver_field(
            stats,
            ("res_primal", "primal_residual", "res_pri", "pres"),
        ),
        "dual_residual": _native_solver_field(
            stats,
            ("res_dual", "dual_residual", "res_du", "dres"),
        ),
        "absolute_gap": _native_solver_field(
            stats,
            ("gap_abs", "absolute_gap", "abs_gap", "gap"),
        ),
        "relative_gap": _native_solver_field(
            stats,
            ("gap_rel", "relative_gap", "rel_gap"),
        ),
        "termination_status": _native_solver_status(stats),
    }


def solve_problem_with_advisory_capture(
    problem: Any,
    *,
    solver: str | None,
    warm_start: bool | None,
    phase: str,
    attempt_identifier: str,
    solve_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Execute one existing solve and audit warnings without another solve."""

    collector = _ACTIVE_COLLECTOR.get()
    kwargs = {} if solve_kwargs is None else dict(solve_kwargs)
    if warm_start is not None:
        kwargs["warm_start"] = warm_start
    if collector is None:
        if solver is None:
            return problem.solve(**kwargs)
        return problem.solve(
            solver=solver,
            **kwargs,
        )

    started = time.perf_counter()
    caught: list[warnings.WarningMessage] = []
    result = None
    exception: BaseException | None = None
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            if solver is None:
                result = problem.solve(**kwargs)
            else:
                result = problem.solve(
                    solver=solver,
                    **kwargs,
                )
        caught.extend(recorded)
    except BaseException as exc:
        exception = exc
    runtime = time.perf_counter() - started
    context = copy.deepcopy(_ACTIVE_CONTEXT.get())
    scope = context.pop("solver_scope", "")
    resolved_phase = str(scope or phase)
    stats = getattr(problem, "solver_stats", None)
    native_diagnostics = solver_native_diagnostics(stats)
    collector.records.append(
        {
            **context,
            "phase": resolved_phase,
            "attempt_identifier": str(attempt_identifier),
            "solver_name": str(solver or getattr(stats, "solver_name", "default")),
            "warm_cold_status": (
                "default"
                if warm_start is None
                else "warm" if warm_start else "cold"
            ),
            "solver_status": (
                "exception"
                if exception is not None
                else str(getattr(problem, "status", "unknown")).strip().lower()
            ),
            "solver_iterations": (
                None if stats is None else getattr(stats, "num_iters", None)
            ),
            "solver_runtime_seconds": float(runtime),
            "solver_reported_runtime_seconds": (
                None if stats is None else getattr(stats, "solve_time", None)
            ),
            "solver_native_diagnostics": native_diagnostics,
            "solver_primal_residual": native_diagnostics["primal_residual"],
            "solver_dual_residual": native_diagnostics["dual_residual"],
            "solver_absolute_gap": native_diagnostics["absolute_gap"],
            "solver_relative_gap": native_diagnostics["relative_gap"],
            "solver_native_termination_status": native_diagnostics[
                "termination_status"
            ],
            "warnings": [
                {
                    "category": item.category.__name__,
                    "message": str(item.message),
                    "filename": str(item.filename),
                    "lineno": int(item.lineno),
                }
                for item in caught
            ],
            "exception_type": (
                "" if exception is None else type(exception).__name__
            ),
            "exception_message": (
                "" if exception is None else str(exception)
            ),
        }
    )
    for item in caught:
        warnings.warn_explicit(
            item.message,
            item.category,
            item.filename,
            item.lineno,
        )
    if exception is not None:
        raise exception
    return result
