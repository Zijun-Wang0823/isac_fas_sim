from __future__ import annotations

from typing import Any

import numpy as np

from core.types import CSISummaryFeatures


def _comm_noise(noise: Any, num_users: int) -> np.ndarray:
    arr = np.asarray(noise, dtype=float)
    if arr.ndim == 0:
        arr = np.full(num_users, float(arr))
    if arr.shape != (num_users,):
        raise ValueError(f"sigma2_user must have shape ({num_users},)")
    return arr


def _sensing_noise(noise: Any, num_objects: int, num_rb: int) -> np.ndarray:
    arr = np.asarray(noise, dtype=float)
    if arr.ndim == 0:
        arr = np.full((num_objects, num_rb), float(arr))
    elif arr.ndim == 1 and arr.shape == (num_objects,):
        arr = np.repeat(arr[:, None], num_rb, axis=1)
    if arr.shape != (num_objects, num_rb):
        raise ValueError(f"sigma2_sensing must have shape ({num_objects}, {num_rb})")
    return arr


def extract_csi_summary_features(
    h: Any,
    a: Any,
    sigma2_user: Any,
    sigma2_sensing: Any,
    p0: float,
    eps: float,
) -> CSISummaryFeatures:
    h_arr = np.asarray(h, dtype=complex)
    a_arr = np.asarray(a, dtype=complex)
    if h_arr.ndim != 3:
        raise ValueError("h must have shape [K, B, N_a]")
    if a_arr.ndim != 3:
        raise ValueError("a must have shape [U, B, N_a]")
    num_users, num_rb, num_active_ports = h_arr.shape
    num_objects, sensing_rb, sensing_ports = a_arr.shape
    if sensing_rb != num_rb or sensing_ports != num_active_ports:
        raise ValueError("h and a must share B and N_a dimensions")
    if p0 <= 0 or eps <= 0:
        raise ValueError("p0 and eps must be positive")

    sigma_user = _comm_noise(sigma2_user, num_users)
    sigma_sensing = _sensing_noise(sigma2_sensing, num_objects, num_rb)
    if np.any(sigma_user <= 0) or np.any(sigma_sensing <= 0):
        raise ValueError("noise powers must be positive")

    g_c_kb = np.sum(np.abs(h_arr) ** 2, axis=2)
    g_s_ub = np.sum(np.abs(a_arr) ** 2, axis=2)
    g_c = g_c_kb.T
    g_s = g_s_ub.T
    rate0_c = np.log2(1.0 + float(p0) * g_c / sigma_user[None, :])
    scnr0_s = float(p0) * g_s / sigma_sensing.T

    rho_cc = np.zeros((num_rb, num_users, num_users), dtype=float)
    rho_cs = np.zeros((num_rb, num_users, num_objects), dtype=float)
    rho_ss = np.zeros((num_rb, num_objects, num_objects), dtype=float)

    for b in range(num_rb):
        h_b = h_arr[:, b, :]
        a_b = a_arr[:, b, :]
        hh = h_b.conjugate() @ h_b.T
        ha = h_b.conjugate() @ a_b.T
        aa = a_b.conjugate() @ a_b.T

        denom_cc = np.outer(g_c[b], g_c[b]) + eps
        denom_cs = np.outer(g_c[b], g_s[b]) + eps
        denom_ss = np.outer(g_s[b], g_s[b]) + eps

        rho_cc[b] = np.abs(hh) ** 2 / denom_cc
        rho_cs[b] = np.abs(ha) ** 2 / denom_cs
        rho_ss[b] = np.abs(aa) ** 2 / denom_ss
        np.fill_diagonal(rho_cc[b], 0.0)
        np.fill_diagonal(rho_ss[b], 0.0)

    return CSISummaryFeatures(
        g_c=g_c,
        g_s=g_s,
        rate0_c=rate0_c,
        scnr0_s=scnr0_s,
        rho_cc=rho_cc,
        rho_cs=rho_cs,
        rho_ss=rho_ss,
    )
