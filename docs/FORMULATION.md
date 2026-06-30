# FORMULATION.md

This document is the implementation source of truth for `isac_fas_sim`.

## 1. System overview

The simulator models a downlink near-field OFDM-ISAC system with multi-port fluid antennas at the base station.

The protocol has two time scales:

- Slow epoch `tau`: the top manager selects the active port indices and a holding duration.
- Fast transmission `m`: under fixed ports, CSI is estimated, RB scheduling is performed, FD covariance optimization is solved, HBF is approximated, and metrics are evaluated.

The corrected order is:

```text
Top manager selects port_indices and D_tau
-> FA movement from previous ports to current ports
-> no transmission during movement
-> fixed ports Q_tau
-> selected-placement CSI is generated or estimated
-> CSI-aware scheduler outputs RB masks
-> FD covariance SDP uses full CSI
-> covariance factorization builds FD target factors
-> HBF approximates the FD factors
-> active metrics are evaluated
-> protocol-level averages and reward are computed
```

## 2. Global variables and shapes

| Symbol | Code name | Meaning |
|---|---|---|
| `B` | `num_rb` | number of OFDM resource blocks |
| `K` | `num_users` | number of communication users |
| `U` | `num_objects` | number of sensing objects |
| `N_f` | `num_fa` | number of fluid antenna units |
| `N` | `num_candidate_ports` | number of candidate ports per FA |
| `L` | `num_active_ports_per_fa` | number of active ports per FA |
| `N_a=N_f L` | `num_active_ports` | total number of active radiating ports |
| `N_RF` | `num_rf_chains` | number of RF chains |
| `f_b` | `rb_frequencies[b]` | center frequency of RB `b` |
| `B_RB` | `rb_bandwidth` | bandwidth of one RB |
| `P_max` | `p_max` | active-transmission power budget |
| `T_data` | `data_time` | active data/sensing transmission duration |
| `T_pil` | `pilot_time` | pilot duration per fast transmission |

Canonical shapes:

| Object | Shape |
|---|---|
| `port_indices` | `[N_f, L]` |
| `port_coordinates` | `[N_a, d_p]` |
| `h` | `[K, B, N_a]` |
| `a` | `[U, B, N_a]` |
| `H` | `[K, B, N_a, N_a]` |
| `A` | `[U, B, N_a, N_a]` |
| `M_c` | `[B, K]` |
| `M_s` | `[B, U]` |
| `g_c` | `[B, K]` |
| `g_s` | `[B, U]` |
| `rho_cc` | `[B, K, K]` |
| `rho_cs` | `[B, K, U]` |
| `rho_ss` | `[B, U, U]` |

## 3. Top manager

### 3.1 Input

The top-manager state is:

```text
s_top_tau = (
    X_user_tau,
    X_obj_tau,
    port_indices_{tau-1},
    rate_history_{tau-1},
    sensing_history_{tau-1},
    violation_history_{tau-1},
    E_sw(tau-1),
    tau_sw(tau-1)
)
```

The top manager does not use current selected-placement CSI.

### 3.2 Output

The top action is:

```text
a_top_tau = (port_indices_tau, D_tau)
```

where:

- `port_indices_tau` is an integer array with shape `[N_f, L]`.
- `port_indices_tau[i,ell]` is the zero-based candidate-port index selected for active port `ell` on FA `i`.
- `D_tau` is an integer holding duration in `{D_min, ..., D_max}`.

Do not implement continuous port coordinates as the primary top action.

## 4. Discrete port geometry

Each FA has `N` candidate ports on a line of length:

```text
W * lambda_c
```

The adjacent spacing is:

```text
Delta_d = W * lambda_c / (N - 1)
```

Python uses zero-based port indices. For candidate index `k`, the offset from the first candidate port is:

```text
offset = k * Delta_d
```

For each FA `i`, active ports are unordered. Therefore, switching distance must use minimum-movement matching between previous and current active-port sets.

## 5. Switching cost

For each FA `i`, compute Hungarian matching between previous and current active ports.

Let:

```text
D_sum_i = total matched movement distance of all active ports on FA i
D_max_i = largest matched single-port movement distance on FA i
u_i = movement speed of FA i
P_u_i = movement power of FA i
```

Then:

```text
E_sw(tau) = sum_i (P_u_i/u_i) * D_sum_i
```

```text
tau_sw(tau) = max_i D_max_i/u_i
```

No data or sensing waveform is transmitted during `tau_sw(tau)`.

## 6. Cycle time

For slow epoch `tau`:

```text
T_cycle(tau) = tau_sw(tau) + sum_{m=1}^{D_tau} (T_pil + T_data)
```

If the first implementation uses one pilot block per fast transmission, this is the correct expression.
If a later version uses one pilot block per slow epoch, replace the sum by:

```text
T_cycle(tau) = tau_sw(tau) + T_pil + D_tau*T_data
```

The first implementation uses one pilot per fast transmission.

## 7. Channel model

After fixed ports are known, generate selected-placement CSI.

Communication channel:

```text
h[k,b,n] = sum_l alpha[l,k] * exp(-j*2*pi*f_b*tau_path[l,k]) * response_l[n]
```

Sensing channel/steering vector:

```text
a[u,b,n] = sum_l beta[l,u] * exp(-j*2*pi*f_b*tau_s[l,u]) * response_s_l[n]
```

The first channel implementation uses spherical-wave distance-based response:

```text
response_n(f) = exp(-j*2*pi*f*d_n/c) / max(d_n, d_min_channel)
```

where:

- `q_n` is active port coordinate `n`.
- `p` is user/object/scatterer position.
- `d_n = ||p - q_n||_2`.
- `c` is light speed.
- `d_min_channel` prevents division by zero.

Define Gram matrices:

```text
H[k,b] = h[k,b] h[k,b]^H
A[u,b] = a[u,b] a[u,b]^H
```

## 8. CSI summary features for scheduler

The scheduler uses summary features, not full complex vectors.

Full CSI is still used by FD and metrics.

Define:

```text
g_c[b,k] = ||h[k,b]||_2^2
```

```text
g_s[b,u] = ||a[u,b]||_2^2
```

```text
rate0_c[b,k] = log2(1 + P0*g_c[b,k]/sigma2_user[k])
```

```text
scnr0_s[b,u] = P0*g_s[b,u]/sigma2_sensing[u,b]
```

```text
rho_cc[b,k,r] = |h[k,b]^H h[r,b]|^2 / (||h[k,b]||^2 ||h[r,b]||^2 + eps)
```

```text
rho_cs[b,k,u] = |h[k,b]^H a[u,b]|^2 / (||h[k,b]||^2 ||a[u,b]||^2 + eps)
```

```text
rho_ss[b,u,v] = |a[u,b]^H a[v,b]|^2 / (||a[u,b]||^2 ||a[v,b]||^2 + eps)
```

Set:

```text
rho_cc[b,k,k] = 0
rho_ss[b,u,u] = 0
```

## 9. CSI-aware scheduler

The first implementation is a deterministic heuristic scheduler.

Input:

```text
CSISummaryFeatures
queue lengths
rate violations
sensing histories
```

Output:

```text
M_c[B,K]
M_s[B,U]
```

Constraints:

```text
sum_k M_c[b,k] <= G_max
sum_u M_s[b,u] <= U_max
```

The scheduler chooses strong channels, urgent users, under-served objects, low-overlap user groups, and communication-sensing compatible pairs.

## 10. FD covariance optimization

The FD solver uses full CSI and the masks.

Variables:

```text
C_{k,b} >= 0 Hermitian PSD
S_b >= 0 Hermitian PSD
xi_{k,b} >= 0
R_x,b = sum_{k in G_b} C_{k,b} + S_b
```

Communication SINR:

```text
gamma_kb = tr(H_kb C_kb) /
    (sum_{r != k} tr(H_kb C_rb) + tr(H_kb S_b) + sigma2_k)
```

SINR constraint:

```text
tr(H_kb C_kb) >= Gamma_min[k,b]*(sum_{r != k} tr(H_kb C_rb) + tr(H_kb S_b) + sigma2_k) - xi_kb
```

Sensing objective uses total covariance:

```text
sum_b sum_{u in U_b} omega[u,b] * tr(A_ub R_x,b)
```

The FD objective is active-transmission physical-layer optimization. It does not include switching delay.

## 11. Covariance factorization

FD covariance matrices are not assumed rank-one.

For each scheduled communication covariance:

```text
C_{k,b} = U Lambda U^H
W_c = U_+ Lambda_+^{1/2}
```

For sensing covariance:

```text
S_b = U_s Lambda_s U_s^H
W_s = U_s+ Lambda_s+^{1/2}
```

The FD target factor is:

```text
W_fd[b] = [user factors, sensing factor]
```

Preserve column slices for each user and for sensing.

## 12. Active metrics

Active HBF/FD rate does not include switching delay:

```text
R_tx[k] = sum_{b in B_k} B_RB*log2(1 + gamma_kb)
```

Active sensing score:

```text
S_tx = sum_b sum_{u in U_b} omega[u,b] * tr(A_ub R_x,b)
```

## 13. Protocol-level aggregation

Wall-clock average rate over a slow epoch:

```text
R_avg[k] = sum_{m=1}^{D_tau} T_data*R_tx[k,m] / T_cycle(tau)
```

Wall-clock sensing score:

```text
S_avg = sum_{m=1}^{D_tau} T_data*S_tx[m] / T_cycle(tau)
```

Transmit energy:

```text
E_tx = sum_m T_data * sum_b tr(R_x[b,m])
```

Total energy:

```text
E_tot = E_tx + E_sw + T_cycle*P_c
```

Top reward:

```text
r_top = S_avg
        - lambda_rate * sum_k max(R_min[k] - R_avg[k], 0)
        - lambda_switch_power * E_sw/T_cycle
        - lambda_switch_delay * tau_sw/T_cycle
```
