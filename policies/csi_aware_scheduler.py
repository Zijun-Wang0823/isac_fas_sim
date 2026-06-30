from __future__ import annotations

from typing import Any

import numpy as np

from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(length, float(arr))
    if arr.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr


def _normalize_nonnegative(value: np.ndarray) -> np.ndarray:
    clipped = np.maximum(np.asarray(value, dtype=float), 0.0)
    max_value = float(np.max(clipped, initial=0.0))
    if max_value <= 0:
        return np.zeros_like(clipped)
    return clipped / max_value


class HeuristicCSIAwareScheduler:
    def __init__(
        self,
        config: SystemConfig,
        *,
        queue_weight: float = 0.25,
        violation_weight: float = 0.75,
        user_overlap_penalty: float = 2.0,
        sensing_need_weight: float = 0.5,
        comm_sensing_overlap_penalty: float = 1.0,
        sensing_overlap_penalty: float = 1.0,
    ) -> None:
        self.config = config
        self.queue_weight = float(queue_weight)
        self.violation_weight = float(violation_weight)
        self.user_overlap_penalty = float(user_overlap_penalty)
        self.sensing_need_weight = float(sensing_need_weight)
        self.comm_sensing_overlap_penalty = float(comm_sensing_overlap_penalty)
        self.sensing_overlap_penalty = float(sensing_overlap_penalty)

    def schedule(
        self,
        csi: CSISummaryFeatures,
        q_buf: Any,
        rate_violation: Any,
        sensing_history: Any,
    ) -> ScheduleAction:
        csi.validate(self.config)
        q = _normalize_nonnegative(_vector(q_buf, self.config.num_users, "q_buf"))
        violations = _normalize_nonnegative(
            _vector(rate_violation, self.config.num_users, "rate_violation")
        )
        history = _vector(
            sensing_history, self.config.num_objects, "sensing_history"
        )
        sensing_need = _normalize_nonnegative(np.max(history, initial=0.0) - history)

        M_c = np.zeros((self.config.num_rb, self.config.num_users), dtype=bool)
        M_s = np.zeros((self.config.num_rb, self.config.num_objects), dtype=bool)

        user_urgency = self.queue_weight * q + self.violation_weight * violations
        for b in range(self.config.num_rb):
            base_user_score = csi.rate0_c[b] + user_urgency
            selected_users: list[int] = []
            for _ in range(min(self.config.g_max, self.config.num_users)):
                adjusted = base_user_score.copy()
                if selected_users:
                    adjusted -= self.user_overlap_penalty * np.sum(
                        np.take(csi.rho_cc[b], selected_users, axis=1), axis=1
                    )
                adjusted[selected_users] = -np.inf
                best_user = int(np.argmax(adjusted))
                if not np.isfinite(adjusted[best_user]):
                    break
                selected_users.append(best_user)
                M_c[b, best_user] = True

            base_object_score = csi.scnr0_s[b] + self.sensing_need_weight * sensing_need
            selected_objects: list[int] = []
            for _ in range(min(self.config.u_max, self.config.num_objects)):
                adjusted = base_object_score.copy()
                if selected_users:
                    adjusted -= self.comm_sensing_overlap_penalty * np.mean(
                        csi.rho_cs[b, selected_users, :], axis=0
                    )
                if selected_objects:
                    adjusted -= self.sensing_overlap_penalty * np.sum(
                        np.take(csi.rho_ss[b], selected_objects, axis=1), axis=1
                    )
                adjusted[selected_objects] = -np.inf
                best_object = int(np.argmax(adjusted))
                if not np.isfinite(adjusted[best_object]):
                    break
                selected_objects.append(best_object)
                M_s[b, best_object] = True

        action = ScheduleAction(M_c=M_c, M_s=M_s)
        action.validate(self.config)
        return action
