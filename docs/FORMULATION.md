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
h[k,b,n] = h_los[k,b,n] + sum_l h_scatter[l,k,b,n]
```

Sensing channel/steering vector:

```text
a[u,b,n] = a_los[u,b,n] + sum_l a_scatter[l,u,b,n]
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

LoS uses only the direct port-to-receiver spherical response:

```text
h_los[k,b,n] = response_n(f_b, user_k)
a_los[u,b,n] = response_n(f_b, object_u)
```

A one-bounce scatterer path uses exactly the port-to-scatterer and
scatterer-to-receiver geometric responses:

```text
h_scatter[l,k,b,n] =
    alpha[l,k] * response_n(f_b, scatterer[l,k])
    * scalar_response(f_b, scatterer[l,k], user_k)
```

```text
a_scatter[l,u,b,n] =
    beta[l,u] * response_n(f_b, scatterer_s[l,u])
    * scalar_response(f_b, scatterer_s[l,u], object_u)
```

Do not multiply these terms by an additional reference-delay phase. The
spherical responses already contain the physical path phase.

The config switch `path_gain_mode` controls scatterer reflection coefficients:

```text
path_gain_mode = "deterministic"  # default real coefficients
path_gain_mode = "random"         # synthetic random complex phase coefficients
```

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

### 9.1 Fast-layer reward

Layer 2 uses an active-slot reward that is separate from the slow/top reward:

```text
r_fast =
    w_FS * S_tx / S_F0
    - w_FR * sum_k active_user[k]
        * max(R_slot_min[k] - R_tx[k], 0) / (R_slot_min[k] + eps_F)
    - w_FQ * sum_k Q_end[k] / (K*Q_0 + eps_F)
    - w_FXi * normalized_FD_SINR_slack
```

Here `active_user[k] = 1` exactly when `sum_b M_c[b,k] > 0`. An
unscheduled user contributes no instantaneous rate-target penalty, while its
queue arrivals, backlog, queue penalty, and scheduling pressure remain active.

The implementation uses these config names:

```text
fast_reward_sensing_weight
fast_reward_rate_weight
fast_reward_queue_weight
fast_reward_slack_weight
fast_reward_sensing_ref
fast_reward_slack_ref
fast_reward_eps
```

This reward must not include switching time, switching energy, movement
distance, port-change penalties, wall-clock averaging, or any Layer-1 movement
cost. The FD solver remains deterministic and only supplies covariance
solutions and SINR slack values used by this reward.

## 10. FD covariance optimization

The FD solver uses full CSI and the masks.

This is the fast-layer sensing-communication trade-off under fixed selected
ports. It maximizes sensing illumination subject to communication SINR
constraints, PSD covariance constraints, and the transmit-power budget. It must
not include antenna switching time, switching energy, circuit energy, pilot
energy, PA efficiency, or a transmit-power penalty in its objective.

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

Queue service uses the full aggregate backend rate without clipping at the QoS
target:

```text
offered_service_bits[k] = effective_data_time * R_tx[k]
departed_bits[k] = min(Q_before[k] + arrivals_before_service[k],
                       offered_service_bits[k])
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
r_top =
    w_S * S_avg / S_0
    - w_R * sum_k active_user_epoch[k]
        * max(R_min[k] - R_avg[k], 0) / (R_min[k] + eps_r)
    - w_Q * sum_k Q_end[k] / (K*Q_0 + eps_r)
    - w_T * tau_sw / (T_cycle + eps_r)
    - w_E * E_sw / (E_0 + eps_r)
```

`active_user_epoch[k]` is the union of the per-transmission scheduled-user
indicators over switching-survivor and normal-data service in the slow epoch.

This is the slow/top-layer movement-performance trade-off. `S_avg` and `R_avg`
are already wall-clock quantities divided by `T_cycle`, so switching delay is
already reflected indirectly through lower wall-clock sensing and rate. The
explicit movement-time weight `w_T` is optional and defaults to zero. Movement
energy enters only through the top reward. Data transmit energy, pilot energy,
circuit energy, PA efficiency, and FD SINR slack penalties are not part of this
top reward.

The implementation uses these canonical config names:

```text
reward_sensing_weight      -> w_S
reward_rate_weight         -> w_R
reward_queue_weight        -> w_Q
reward_move_time_weight    -> w_T
reward_move_energy_weight  -> w_E
reward_sensing_ref         -> S_0
reward_queue_ref           -> Q_0
reward_move_energy_ref     -> E_0
reward_eps                 -> eps_r
```

Legacy `reward_lambda_*` names may still be accepted for old config files, but
new reward computation uses the canonical names internally.

## 14. Discrete Layer-1 exploration and stay-baseline learning

The top manager must remain capable of learning non-stay FAS port actions.
During training, use a decayed forced-move probability:

```text
p_move(t) = p_initial                         for t < warmup_steps
p_move(t) = max(p_final, p_initial*decay^n)   after warmup
```

with canonical config names:

```text
top_explore_move_prob_initial
top_explore_move_prob_final
top_explore_decay
top_explore_warmup_steps
```

When forced movement is active, sample a non-stay discrete port action. If
policy samples stay for a bounded number of attempts, fall back to a local port
mutation. A local mutation starts from the previous port indices, changes one or
more FA rows by bounded integer port steps, clips to valid candidate-port
indices, and avoids duplicate active ports within an FA.

For Layer-1 policy updates, the preferred advantage is the candidate reward
relative to the stay action at the same slow state:

```text
A_top(a) = r_top(s, a) - r_top(s, stay)
```

This prevents early candidate-search training from reinforcing stay merely
because random moving candidates were initially weak. During warmup, training
may prefer non-stay candidates against the stay baseline. After warmup, stay may
be selected when it is genuinely better if
`top_allow_stay_as_winner_after_warmup` is true.

## 15. Optional Scenario-9 continuous full-placement mode

The discrete action in Section 3 remains the primary and backward-compatible
implementation. A separate configuration may set:

```text
port_position_mode = continuous
```

In this mode, Layer 1 uses `ContinuousPlacementTopAction` with a global stay
decision, a `[N_f,L]` normalized full-placement tensor, and one duration from
`top_duration_choices`. It does not use candidate-port indices or
`top_move_deltas`. For each FA, sort the normalized values `u[i,m]` and map:

```text
x[i,m] = m*d_min + (W*lambda_c - (L-1)*d_min)*u_sorted[i,m]
```

where `d_min = minimum_port_spacing_wavelengths*lambda_c`. The environment
stores the resulting SI positions directly as `current_positions_meters` and
passes their physical coordinates to the unchanged wideband near-field
channel, FD covariance optimizer, and grouped-TTD HBF evaluator.

Continuous movement uses fixed sorted element identity within each FA:

```text
delta_d[i,m] = abs(x_target[i,m] - x_current[i,m])
tau_i = max_m delta_d[i,m] / movement_speed[i]
tau_sw = max_i tau_i
E_sw = sum_i movement_power[i]*tau_i
```

An exact stay action reuses `current_positions_meters` and therefore has zero
switching time and energy. Continuous placement, queues, mobility, RNG state,
and Layer-2 history persist between slow steps and are reset only at an episode
boundary. The Layer-1 observation remains selected-placement-CSI blind.

## 16. Continuous Scenario-9 on-policy actor-critic

The optional continuous mode uses an on-policy advantage actor-critic. Its
actor samples the actual behavior variables from:

```text
stay_t ~ Bernoulli(p_theta(s_t))
duration_index_t ~ Categorical(pi_theta,duration(s_t))
z_delta,t[i,m] ~ Normal(mu_delta,theta(s_t)[i,m], sigma_position[m]^2)
```

The exact current placement is included in both actor and critic observations.
For every FA, the placement features contain the four ordered physical
positions divided by `L_FA` and the three adjacent physical gaps divided by
`L_FA`. Aggregate placement statistics may also be present, but they do not
replace these exact coordinates. Neither network receives CSI, FD-HBF gap,
RF-chain state, TTD state, codewords, or future information.

Let `L_free = L_FA - (L-1)*d_min`. The residual policy maps the sampled latent
around the current feasible coordinate without an inverse sigmoid:

```text
u_current[i,m] = (x_current[i,m] - m*d_min) / L_free
u_raw[i,m] = clip(u_current[i,m]
                  + rho_position*tanh(z_delta,t[i,m]), 0, 1)
u_target[i,:] = sort(u_raw[i,:])
x_target[i,m] = m*d_min + L_free*u_target[i,m]
```

`rho_position` is a training/diagnostic exploration radius expressed in the
same normalized feasible coordinate; its configured value is logged in both
wavelengths and meters. The environment action remains an absolute target
placement. A zero residual reconstructs the exact current placement, including
the `0` and `1` boundaries. The residual-mean output layer is initialized to
zero, and `position_log_std` is trainable, bounded, and stored exactly in v4
checkpoints. Continuous Scenario-9 training has no forced epsilon mixture.

Because a stay action ignores the sampled position latent, its exact behavior
log probability and sampled conditional entropy are:

```text
log pi(a_t|s_t) = log pi_stay(b_t|s_t)
                  + log pi_duration(d_t|s_t)
                  + beta_position*1{b_t=move}
                    *(1/(N_f*L))*sum_i,m log pi_position(z_delta,t[i,m]|s_t)

H_t = H_stay + H_duration
      + 1{b_t=move}*(1/(N_f*L))*sum_i,m H_position[i,m]
```

The explicit `beta_position` is a trainer setting and is stored and logged.
The dimension means prevent the 512-element position score and entropy from
growing only because more FAs are present.

Consequently, a stay transition gives zero gradient to both the position-mean
head and `position_log_std`, while the stay and duration heads still update.
The rollout records the current feasible coordinate and the final executed
ordered target. The next critic observation contains that executed placement
as its exact current placement.

After legal observation preprocessing, the actor has separate
`stay_duration_trunk` and `position_trunk` parameter blocks. The position
gradient never backpropagates through the stay/duration trunk. The
stay/duration trunk receives `[global_features, flatten(ordered_FA_embeddings)]`;
therefore it directly observes all ordered per-FA positions, ordered gaps, and
FA order rather than only aggregate placement statistics. The value critic
uses its own ordered flattening of the same gap-blind observation. Neither path
receives CSI, FD-HBF gaps, RF-chain state, TTD state, codewords, or future
information.

For a slow action spanning `d_t` fast intervals, define the SMDP discount:

```text
Gamma_t = gamma_fast ** d_t
```

Finite episode length is a time-limit truncation of a continuing process, not
a physical terminal. The rollout stores `terminated` and `truncated`
separately. With `lambda_gae` and critic value `V_t`, define:

```text
bootstrap_t = 0                         if terminated_t
bootstrap_t = V_phi(s_{t+1})            otherwise, including truncated_t
delta_t = r_t + Gamma_t*bootstrap_t - V_phi(s_t)
A_t = delta_t + Gamma_t*lambda_gae*A_{t+1}
G_t = A_t + V_phi(s_t)
```

GAE recursion does not cross a terminated boundary, a time-limit truncation,
an episode change, or a noncontiguous rollout row. A truncated final row still
uses its nonzero `V_phi(s_{t+1})` bootstrap. Raw `G_t` is the critic target.
The actor uses the stable rollout normalization:

```text
A_norm,t = (A_t - mean(A))/(std(A) + epsilon)
```

If the rollout has fewer than two samples or its standard deviation is below
the configured tolerance, the normalized actor advantage is the documented
zero fallback while raw returns still train the critic. All actor heads,
including duration, use `A_norm`. The actor maximizes:

```text
mean_t[A_norm,t*log pi_theta(a_t|s_t) + alpha_H*H(pi_theta(.|s_t))]
```

and the critic minimizes mean squared return error. Actor and critic gradients
must be finite and are clipped by one configured global norm. Matched exact
stay remains a diagnostic comparison only and has auxiliary training
coefficient zero.

Scenario 9 always uses scenario seed `20202`. A trajectory offset `q` is
constructed by creating that same seeded environment and executing `q` exact
stay warm-up slow steps with a fixed configured warm-up duration. A new seed is
never used as an offset. Training and validation offset lists are disjoint and
their state-combination hashes are stored in v4 checkpoints. Deterministic
initial placements are:

```text
full_aperture_uniform = [0, 8, 16, 24] lambda
compact_left          = [0, 0.5, 1.0, 1.5] lambda
compact_center        = [11.25, 11.75, 12.25, 12.75] lambda
```

`inherited_stale` initialization applies one of these source placements and
then advances only with exact stay actions. Metadata records the source mode,
stay-warm-up count, selected duration, trajectory offset, and elapsed seconds.
Geometry, queues, mobility, RNG state, and Layer-2 history all persist.

For continuous per-FA actuators, the switching normalization references are:

```text
tau_ref = L_FA / min_i movement_speed[i]
E_ref = sum_i movement_power[i]*L_FA/movement_speed[i]
```

There is no factor of `num_active_ports_per_fa` in continuous `E_ref`. The old
discrete normalization remains unchanged.

## 17. Continuous-mode queue-aware orthogonal joint scheduler

The old discrete path continues to use `HeuristicCSIAwareScheduler`. The
continuous 16-RF path uses the deterministic
`QueueAwareOrthogonalJointScheduler`. Its parameters live in
`JointSchedulerConfig` and have a separate `scheduler_config_hash`; they do not
modify the physical-system configuration hash.

For RB `b`, communication user `k`, and sensing object `u`, define the binary
joint assignment:

```text
z[b,k,u] in {0,1}
M_c[b,k] = sum_u z[b,k,u]
M_s[b,u] = sum_k z[b,k,u]
```

The continuous scheduler defaults to the power-consistent reference mode
`equal_share_total_power`. The legacy mode
`legacy_per_rb_full_power` remains available only for backward-compatible
diagnostics. With `B_active` active communication RBs:

```text
P_ref_legacy = reference_power
P_ref_equal = P_total/B_active
snr_legacy[b,k] = 2^rate0_c[b,k] - 1
R_hat_raw[b,k,t] = B_RB*log2(1 + snr_legacy[b,k]*P_ref_equal/P_ref_legacy)
R_hat_cal[b,k,n,t] = eta_mean[k,n,t]*R_hat_raw[b,k,t]    [bit/s]
D_hat_cal[b,k,n,t] = T_data*R_hat_cal[b,k,n,t]          [bit]
```

Here `n in {1,2,3,4}` is the user's resulting communication-RB count. During
sequential assignment the marginal score uses the next count cell. The final
assigned prediction is recomputed with one consistent final-count cell rather
than summing mixed temporary count cells.

`rate0_c` is spectral efficiency in bit/s/Hz at the configured legacy
reference power. Bandwidth is multiplied exactly once. Scheduler diagnostics
persist `reference_power_mode`, `active_rb_count`, `total_power_budget`, and
`P_reference_per_rb`. Starting from the current queue `Q_remaining[k]`, the sequential
marginal queue relief is:

```text
L_Q[b,k] = min(Q_remaining[k], D_hat_cal[b,k]) / Q_ref
Q_remaining[k] <- max(Q_remaining[k] - D_hat_cal[b,k], 0)
```

For a frozen per-user target, the residual predicted QoS deficit and relief are:

```text
R_assigned_pred[k] = sum of already assigned R_hat_cal[b,k]
D_qos[k] = max(R_target[k] - R_assigned_pred[k], 0)
L_qos[b,k] = min(D_qos[k], R_hat_cal[b,k])/(R_target[k] + epsilon_qos)
```

The normalized communication marginal utility is configured by
`FeasibilityAwareQoSConfig`:

```text
C[b,k] = 0.45*L_Q[b,k]
         + 0.30*L_qos[b,k]
         + 0.10*R_tilde_cal[b,k]
         + 0.10*V_tilde[k]
         + 0.05*A_c_tilde[k]
         - w_Gc*G_c[b,k]
```

Here `V_tilde` is the prior active-user actual-HBF rate violation,
`A_c_tilde` is explicit communication service age, and `G_c` is the normalized
causal predecision grouped-TTD realizability cost when available.

The sensing quality proxy is `log(1 + scnr0_s[b,u])`, normalized within each
RB. Sensing need combines explicit sensing service age with the deficit from
the cumulative sensing assignment history. With `m_u` already assigned RBs:

```text
S[b,u] = 0.40*S_tilde[b,u]
         + 0.60*A_s_tilde[u]
         - w_Gs*G_s[b,u]
         - eta_s*m_u
```

The feature extractor computes transmit-side communication-sensing
correlation directly from channel vectors of the same active-array dimension:

```text
rho_cs[b,k,u] = |h[b,k]^H a[b,u]|^2
                / (||h[b,k]||_2^2*||a[b,u]||_2^2 + epsilon)
O[b,k,u] = 1 - rho_cs[b,k,u]
```

No unrelated tensors are flattened to form this quantity. The final joint
score is:

```text
J[b,k,u] = 0.50*C[b,k] + 0.30*S[b,u] + 0.20*O[b,k,u]
```

The intended optimization is:

```text
maximize sum_b sum_k sum_u z[b,k,u] J[b,k,u]

subject to
    sum_k sum_u z[b,k,u] = 1                 for every b
    1 <= n_k = sum_b sum_u z[b,k,u] <= 4    for every traffic user k
    1 <= m_u = sum_b sum_k z[b,k,u] <= 5    for every sensing object u
    z[b,k,u] = 0 when rho_cs[b,k,u] exceeds the active threshold
```

Because `L_Q` and the sensing count penalty change after each assignment, this
is a sequential state-dependent marginal objective rather than a fixed-score
MILP. The implementation therefore uses deterministic staged assignment:

1. Stage A covers traffic-bearing communication users in queue, violation, and
   service-age urgency order.
2. Stage B covers any still-uncovered sensing objects.
3. Stage C repairs nonzero `D_qos[k]` before ordinary residual filling, while
   respecting the four-RB user cap, five-RB object cap, and active correlation
   threshold.
4. Stage D fills remaining RBs while recomputing residual queue relief, QoS
   relief, and sensing count penalties.
5. Stage E applies bounded single-pair replacements and user/object RB swaps,
   accepting only constraint-preserving strict objective improvements.

Candidate ties are resolved by final score, lower current assignment count,
larger residual queue and service age, lower `rho_cs`, then smaller RB, user,
and object indices. The preferred `rho_cs` threshold is `0.50`; deterministic
relaxation uses `0.50 -> 0.70 -> 0.90 -> 1.00` only when the current staged
coverage/cap subproblem has no admissible pair. The active threshold,
relaxation count, newly admitted pair count, selected score components, and
assigned-correlation quantiles are logged.

After each real interval, explicit scheduler history is updated from the
actual assignment, actual grouped-TTD HBF rate, actual queue departure, and
actual active-user violation. This state is included in environment snapshots
and exact-resume checkpoints. Scheduler proxies select pairs only. Reported
rate, queue service, sensing utility, QoS violation, queue evolution, and both
Layer-1 rewards remain authoritative outputs of:

```text
schedule -> reduced FD -> grouped-TTD HBF -> actual HBF metrics
```

## 18. Feasibility-aware relative QoS for continuous Layer 1

The old discrete 32-RF path retains its fixed active-user QoS behavior. The
continuous 16-RF path uses `FeasibilityAwareQoSConfig`; its normalized
`qos_config_hash` is scheduler/training metadata and is excluded from both
physical-system hashes.

At the beginning of slow decision `t`, before applying the candidate movement,
the environment computes a legal reference assignment for each user. The
power-consistent diagnostic upper proxy `R_ref_upper[k,t]` is the sum of raw
equal-share per-RB proxies selected by a deterministic complete joint schedule that
preserves communication coverage, sensing coverage, `n_k <= 4`, `m_u <= 5`,
and the deterministic correlation threshold/relaxation rules. It is never an
all-16-RB or communication-only allocation, and it is not described as an
actually achievable HBF rate.

Mean scheduler calibration and safe-reference calibration are independent.
The exact equations are:

```text
g_raw_to_actual[k,n,t] = R_actual_hbf[k,t]
                         /(R_predicted_assigned_raw_power_consistent[k,t]
                           + qos_epsilon_bps)
g_safe[k,n,t] = bounded lower-quantile_tau of rolling valid
                g_raw_to_actual[k,n] samples
R_ref_safe[k,t] = g_safe[k,n_ref,t]*R_ref_upper[k,t]
R_ref_predecision[k,t] = R_ref_safe[k,t]
R_target[k,t] = min(qos_absolute_target_bps,
                    qos_relative_fraction
                    *max(R_ref_safe[k,t], qos_reference_floor_bps))
```

`tau` is configurable. `safe_min_samples` is strict. In default
`absolute_target_until_calibrated` mode, a cell below this count uses exactly
`R_target=10 Mbps`; no arbitrary multiplicative factor is used to synthesize a
smaller target. `audit_prior_until_online_calibrated` is legal only with a
declared disjoint audit split. Rolling raw-to-actual samples and counts are
maintained separately for every `[k,n]` cell.

`R_ref_predecision`, `R_ref_safe`, `R_target`, and the floor-active mask are
frozen for every fast interval in the chosen duration. Matched move/stay
branches from the same continuation state therefore use identical denominator
vectors. They are persisted in environment continuation state, checkpoints,
transition logs, and diagnostics. A new reference is formed only at the next
slow decision.

After each scientifically valid FD/HBF interval with positive raw assigned
prediction and final assigned count `n`:

```text
ratio_mean[k,t] = R_actual_hbf[k,t]
                  /(R_predicted_assigned_raw_power_consistent[k,t]
                    + qos_epsilon_bps)
ratio_clip[k,t] = clip(ratio_mean[k,t], hbf_ratio_min, hbf_ratio_max)
eta_mean[k,n,t+1] = (1 - hbf_calibration_beta)*eta_mean[k,n,t]
                    + hbf_calibration_beta*ratio_clip[k,t]
eta_mean[k,n,0] = 1
```

Only the matching `[k,n]` cell updates. Unscheduled users, different count
cells, users with a nonpositive raw prediction, and invalid FD/HBF transitions
receive no fabricated update. `eta_mean` is used only for queue service, QoS
relief, rate-quality, and assignment scoring. It never appears in the
definition of `g_raw_to_actual` or `R_ref_safe`. The full `[K,4]` `eta_mean`
matrix, rolling raw-to-actual buffers, sample counts, and calibration
provenance are checkpointed and restored exactly.

Two calibration modes are explicit. `online_only` is the default and never
initializes from audit rows. `audit_calibrated_prior` uses deterministic
bidirectional offset folds: Fold A calibrates on every placement at offset 0
and validates at offset 1; Fold B reverses the offsets. Both sides contain
`compact_left`, `compact_center`, and `full_aperture_uniform`. Split identity
hashes and per-`[k,n]` coverage are persisted. Validation rows never initialize
state, and no audit row is an RL transition.

For actual grouped-TTD HBF user rate `R_actual_hbf[k,t]` and scheduled-user
indicator `active[k,t]`, instantaneous QoS violation is:

```text
violation[k,t] = active[k,t]
                 * max(R_target[k,t] - R_actual_hbf[k,t], 0)
                 /(R_target[k,t] + qos_epsilon_bps)
```

An unscheduled user has zero instantaneous QoS violation. This does not stop
its arrivals, backlog, or drops. Queue departure is still only actual grouped-
TTD HBF service, and exact queue conservation remains mandatory.

The diagnostic actual reference is defined separately:

```text
R_ref_actual[k,t] = max actual grouped-TTD HBF aggregate rate found over
                    audited legal joint allocations with n_k in {1,2,3,4}
```

It is diagnostic-only and is never used as RL training data. Relative QoS does
not itself imply queue stability. Bounded reports must also show cumulative
arrivals, cumulative actual departures, queue slope, drops, and
service-to-arrival ratios. Feasibility classes are:

```text
fixed_qos_feasible                         if R_ref >= R_abs
queue_stable_but_fixed_qos_infeasible      if arrival_rate <= R_ref < R_abs
traffic_infeasible                         if R_ref < arrival_rate
```

## 19. Five-stage rate decomposition

Diagnostics measure the same channel, schedule, noise, bandwidth, global user
indices, and sensing pairing through:

```text
legacy full-power proxy
-> equal-share total-power proxy
-> optimized FD covariance
-> compact FD covariance factor
-> grouped-TTD HBF
```

For a scheduled pair `(b,k)`, the FD covariance stage is:

```text
d_fd = h^H C[k,b] h
i_comm_fd = sum_{j != k} h^H C[j,b] h
i_sense_fd = h^H S[b] h
sinr_fd = d_fd/(i_comm_fd + i_sense_fd + sigma2[k])
R_fd = B_RB*log2(1 + sinr_fd)
```

The compact factors reconstruct `C_compact=W_k W_k^H` and
`S_compact=W_s W_s^H`. Compact and HBF desired/interference powers use
`||h^H W||_2^2`; no 512-by-512 dense covariance is required. Original rank,
retained rank, original power, retained power, discarded power, and retained
power fraction are persisted. Compact-factor loss is reported separately from
grouped-TTD realization loss.

Every active RB records `scheduled_global_user`, FD user index, compact and HBF
column slices, final metric user, and scheduled sensing object. A mismatch
fails the diagnostic. Rates are bit/s after one bandwidth multiplication, user
rates sum only assigned RBs, power/noise are watts, FD power is checked against
the single global budget, and HBF power is reconciled to its FD target.

## 20. HBF engineering and communication validity

Engineering status is read only from `hbf_result.status`; an absent audit key
cannot default it to success. Engineering-valid grouped-TTD HBF requires:

```text
hbf_result.status == "ok"
finite F_RF, F_RF_by_rb, F_BB, and W_hbf
hbf_hardware_feasibility_pass == True
strict M0-M2 mode: hbf_power_match_pass == True
reoptimized M3-M4 mode: hbf_power_budget_pass == True
finite approximation and factorization diagnostics
```

Communication validity is separate. Diagnostics persist per-RB gamma-constraint
satisfaction and aggregate active-user rate-target satisfaction as distinct
quantities, together with the minimum HBF SINR margin,
minimum desired-gain retention versus compact FD, and maximum sensing
interference ratio versus compact FD. An engineering-valid realization may be
communication-invalid; this does not alter `hbf_result.status`.

## 21. Communication-preserving grouped-TTD HBF

HBF execution is active when either `use_hbf=True` or
`layer2_gap_input_mode == "predecision_and_history"`. A new scientific run
must explicitly select one canonical mode whenever execution is active:

```text
M0 legacy_unweighted
M1 stream_normalized
M2 channel_aware
M3 fixed_direction_rank_one_communication_repair
M4 fixed_analog_full_covariance_sensing_first
```

The historical persisted M3 alias `qos_repair` remains readable and retains
its source hash. Snapshot and continuation state store the canonical mode,
persisted source mode, mode source, effective algorithm hash, and realized-gap
schema version. A conflicting explicit/restored mode is an error. Disabled HBF
execution has no active HBF calibration hash.

The compact factor stream order is explicit for every RB: all global user
slices `user_0,...,user_(K-1)` are followed by the sensing slice. Each persisted
stream row records its RB, global user or sensing object, factor-column range,
compact power, scheduled flag, QoS target, `gamma_min`, and effective weight.
Ambiguous, duplicate, overlapping, or incomplete stream maps are errors.

The callable legacy mode is:

```text
hbf_objective_mode = legacy_unweighted_frobenius
L_legacy = sum_b ||W_compact[b] - F_RF[b] F_BB[b]||_F^2
```

It retains the original unweighted least-squares and grouped-TTD alternating
updates. The normalized mode uses, for every scheduled stream `r`:

```text
E_r_rel = ||W_compact_r - W_hbf_r||_F^2
          /(||W_compact_r||_F^2 + epsilon_stream)
L_stream = sum_comm E_c_rel + alpha_sensing*sum_sensing E_s_rel
```

The implemented effective inverse-energy weights include
`epsilon_stream` and are clipped to `[stream_weight_min,stream_weight_max]`.
The channel-aware mode adds:

```text
E_channel[b,k] = |h[b,k]^H(w_compact[b,k] - w_hbf[b,k])|^2
                 /(|h[b,k]^H w_compact[b,k]|^2 + epsilon_channel)
L_channel = L_stream + lambda_channel*sum_(b,k) E_channel[b,k]
```

An optional one-sided sensing-leakage increase term is available through
`lambda_interference`, but it is disabled in the deployment mode.

## 22. Fixed-analog rank-one communication repair (M3)

After grouped-TTD analog fitting, `F_RF[b]` is fixed. The first measured repair
uses rank-one digital covariance rays selected from the fitted factors and the
effective channels:

```text
C_BB[b] = p_c[b] v_c[b] v_c[b]^H
S_BB[b] = p_s[b] v_s[b] v_s[b]^H
h_eff[b,k] = F_RF[b]^H h[b,k]
```

For the configured one-communication-user-per-RB system, it solves the convex
power-and-slack problem:

```text
|h_eff^H v_c|^2 p_c
  >= gamma_min*(|h_eff^H v_s|^2 p_s + noise) - xi

|h_eff^H v_c|^2 p_c
  >= minimum_repair_desired_gain_retention*compact_desired_gain

sum_b tr(F_RF[b]^H F_RF[b]
         *(C_BB[b] + S_BB[b])) <= P_total
```

The objective prioritizes normalized QoS slack, then fitted digital-power
deviation and sensing-power retention. No global scalar is applied after a
successful repair. A failed solver or positive slack above tolerance is
reported as `fixed_analog_qos_infeasible`; its top-level `HBFResult.status` is
not `"ok"`. Pre/post rate, SINR, desired gain, sensing interference, sensing
utility, exact non-unitary power, and factorization audits are persisted.

The historical measured artifact used `channel_aware` plus the persisted
`qos_repair` alias, with normalized HBF algorithm hash:

```text
b39f075b1a641015a11d85c6b7bebf28f1f3d3b733c6886432bb1486481f5b10
```

This algorithm hash is separate from the physical `SystemConfig` hash.

## 22.1 Fixed-analog full-covariance sensing-first optimization (M4)

M4 fixes the same frequency-dependent grouped-TTD `F_RF[b]` used by its paired
M3 result and optimizes full Hermitian PSD RF-domain covariances
`C_BB[k,b]` and `S_BB[b]`. Exact non-unitary transmit power is:

```text
G_RF[b] = F_RF[b]^H F_RF[b]
sum_b tr(G_RF[b]*(sum_k C_BB[k,b] + S_BB[b])) <= P_total
```

For each scheduled pair, define

```text
desired_m3[k,b] = h_eff[k,b]^H C_BB_M3[k,b] h_eff[k,b]
rhs_m3[k,b] = gamma_required[k,b]
  *(communication_interference_m3[k,b]
    + sensing_interference_m3[k,b] + noise_k)
s_kb = max(abs(desired_m3[k,b]), abs(rhs_m3[k,b]),
           gamma_required[k,b]*noise_k, physical_slack_scale_floor)
```

and dimensionless `zeta_kb >= 0`. The normalized constraint and physical slack
are

```text
[desired_kb
 - gamma_kb*(communication_interference_kb
             + sensing_interference_kb + noise_k)] / s_kb
 + zeta_kb >= 0

xi_kb_w = s_kb*zeta_kb
```

Stage 1 minimizes `sum zeta_kb`. The legacy RF-covariance Stage 2 applies the
configured sensing objective described in Section 22.5 with

```text
sum zeta <= stage1_min_sum_zeta + total_slack_lock_tolerance
```

and optional pairwise upper locks; pairwise equality is not used. For an
M3-valid case Stage 2 also enforces an unrelaxed numerical guard:

```text
gamma_design = gamma_required*(1 + gamma_guard_relative)
               + gamma_guard_absolute
[desired - gamma_design*(interference + noise)] / gamma_constraint_scale >= 0
gamma_constraint_scale = max(abs(rhs_m3), gamma_design*noise,
                             physical_slack_scale_floor)
```

The independent RHS/noise scale conditions this hard Stage-2 constraint; the
required M3 pair-scale equation above remains the Stage-1 slack definition.
The PSD decision variables are dimensionless. Communication covariance scale
uses `gamma_constraint_scale/||h_eff||^2`, and sensing covariance scale uses
the M3 sensing Frobenius norm or a per-RB power scale. Multiplying these
variables back by their persisted positive scales gives the physical
covariances, so scaling does not alter the feasible set or scientific
sensing-first objective. Both normalized/physical slack, variable scales,
solver statuses, and lock bounds are persisted.

Each solver covariance is Hermitian symmetrized and decomposed as
`X_raw = V diag(lambda) V^H`. Numerically negative eigenvalues are clipped
separately from positive-mode retention. The default positive threshold is
machine scale (`1e-14 W` absolute and zero relative floor), so QoS-critical
positive modes in the `1e-10 W` to `1e-8 W` range survive. Audits distinguish:

```text
||X_raw - X_psd||_F                 PSD projection error
||X_psd - F F^H||_F                 factorization error
global reconstruction error         aggregate over every RB/covariance
desired/interference/gamma/sensing/power functional errors
```

Acceptance uses global and functional errors, not a per-matrix relative error
on a globally negligible covariance. Every user and the sensing factor has an
independent maximum width across RBs; inactive modes are zero-padded. Compact
FD slices are never applied to M4. Column permutation, unitary rotation, and
zero-padding therefore do not change covariance metrics, and sensing rank
greater than one is representable even when a measured optimum is rank one.

Power and communication post-checks remain separate:

```text
raw_covariance_power_valid
physical_power_budget_valid
covariance_factor_power_consistency_valid
power_accounting_finite

raw_covariance_gamma_margin / raw_covariance_gamma_valid
factorized_hbf_gamma_margin / factorized_hbf_gamma_valid
```

Consistency tolerance is an absolute term plus a relative term times the
largest applicable power scale. No blind post-solve factor normalization is
applied. Final M4 acceptance uses factorized HBF gamma, power, sensing, and
rate metrics; per-RB gamma satisfaction and aggregate user rate-target
satisfaction are reported independently.

### 22.1.1 Certified positive-Gram-subspace Stage 2

M4 exposes four hash-active Stage-2 parameterizations:

```text
legacy_rf_covariance
gram_whitened_zero_slack
gram_orthonormal_zero_slack
identity_zero_slack
```

The legacy path retains the RF-coordinate covariance variables, Stage-2
`zeta`, total-slack lock, and optional pairwise locks described above. Small
positive lock tolerances are scientifically valid but can create a poorly
conditioned cone boundary when Stage 1 has already certified numerical-zero
slack. Both positive-Gram-subspace paths remove that redundant boundary only
when all of the following hold:

```text
Stage-1 status == certified_numerical_zero_slack_from_m3
maximum Stage-1 zeta <= m4_zero_slack_elimination_tolerance
scheduled-pair gamma constraints explicitly imply every active-user rate floor
```

The final predicate is audited from
`sum_b B_RB log2(1 + gamma_design[k,b]) >= R_min[k]` over the RBs scheduled to
user `k`. If any predicate is false, M4 uses `legacy_rf_covariance`. On the
certified path Stage 2 creates no slack variable and no slack-lock constraint;
every scheduled pair instead has the hard normalized constraint

```text
[desired - gamma_design*(interference + noise)]
  / gamma_constraint_scale >= 0.
```

For RB `b`, Hermitian eigendecomposition of the analog Gram is

```text
G_RF[b] = U[b] Lambda[b] U[b]^H.
```

Only eigenvalues strictly greater than
`lambda_max*m4_gram_eigenvalue_floor_relative` are retained. With retained
eigenvectors `U_+` and positive eigenvalues `Lambda_+`, the historical
whitened parameterization uses

```text
W_G[b] = U_+[b] Lambda_+[b]^(-1/2),
```

while the diagnostic orthonormal parameterization uses

```text
B_G[b] = U_+[b].
```

When every Gram mode is retained and the retained subspace is the complete RF
covariance space, the production identity parameterization uses

```text
B_G[b] = I,
G_+[b] = G_RF[b].
```

Identity mode is rejected instead of increasing the optimization dimension
when a Gram mode would be discarded. It therefore represents exactly the same
physical covariance set as the full-rank whitened and orthonormal modes,
without an eigenvector-dependent coordinate basis. Eigenvector-based
diagnostic modes normalize each column phase deterministically: the first
largest-magnitude entry is rotated to be real and nonnegative. This changes
neither the subspace nor any reconstructed physical covariance.

For either basis `B`, each communication and sensing covariance is
parameterized as

```text
C_BB[k,b] = B[b] X_C[k,b] B[b]^H,  X_C[k,b] >= 0
S_BB[b]   = B[b] X_S[b]   B[b]^H,  X_S[b]   >= 0.
```

These are positive-eigenspace parameterizations, not full Gram inverses. No
diagonal loading is added. Rank-deficient analog Grams therefore produce PSD
cones of their positive ranks. The orthonormal mode does not apply
`Lambda_+^(-1/2)` and carries the exact reduced physical-power metric:

```text
G_+[b] = B[b]^H G_RF[b] B[b] = Lambda_+[b]
tr(G_RF[b] R_BB[b]) = tr(G_+[b] X_R[b]),
X_R[b] = sum_k X_C[k,b] + X_S[b].
```

For the historical whitened mode, `G_+ = I`, recovering its original
`tr(X_R)` expression. Every RF-coordinate Hermitian coefficient `Q` is
transformed consistently in both modes:

```text
Q_tilde[b] = B[b]^H Q[b] B[b]
tr(Q[b] R_BB[b]) = tr(Q_tilde[b] X_R[b]).
```

The transformed trace identity is used for useful communication power,
inter-user interference, sensing interference, sensing illumination, and
total physical power.
Unscheduled communication covariances remain structurally absent. M3 warm
starts are mapped through the selected basis left inverse into the same
positive eigenspace, which is physically equivalent because the nullspace of
`G_RF` is also null under `F_RF`.

The production default is `identity_zero_slack`. The whitened and orthonormal
modes are retained for controlled coordinate forensics; selecting either is
hash-active and is not an automatic retry or fallback. Production never tries
multiple bases dynamically.

Stage 2 still maximizes exactly the configured sensing objective. Historical
weighted-sum and current-placement-normalized modes retain their original
formulas. The canonical fixed-reference mode and its lexicographic sensing
floor are specified in Section 22.6.

Before use, M4 validates PSD, physical power, hard gamma, implied active-user
rate, sensing finiteness, basis-metric residual, power identity, and
transformed communication/sensing trace identities in reduced coordinates. It
then reconstructs `C_BB` and `S_BB` and runs the existing authoritative PSD,
power, gamma, rate, sensing, and factorization checks in original RF
coordinates.
Passing transformed checks never overrides an original-coordinate failure.
Only the actual factorized grouped-TTD HBF metric can enter reward or queue
accounting. If factorization is not reached, `sensing_utility_hbf` is null,
`actual_hbf_metric_available` and
`actual_hbf_reward_authority_confirmed` are false, and raw covariance sensing
is explicitly diagnostic only. Thus the physical formulation, communication
thresholds, sensing objective, and reward are unchanged; only the numerical
Stage-2 parameterization differs.

## 22.2 M3 certificate and sensing dominance

For identical analog tensor, schedule, channel, sensing weights, gamma, and
power budget, the final M3 factors define

```text
C_BB_M3[k,b] = F_BB_M3_comm[k,b] F_BB_M3_comm[k,b]^H
S_BB_M3[b]   = F_BB_M3_sense[b] F_BB_M3_sense[b]^H
```

This restricted point is audited for PSD, exact Gram-weighted power, gamma
constraints, and sensing objective, then used as an M4 warm start. If the
certificate is valid, an M4 infeasibility report is classified as
`fixed_analog_full_covariance_numerical_failure`. For a comparable accepted FD
reference with matching objective, power, gamma, weights, and tolerance-level
slack, the expected sensing sandwich is

```text
J_sense_M3 <= J_sense_M4 <= J_sense_FD
```

The M3 lower bound is mandatory. The FD upper comparison is marked
non-comparable with an explicit reason when FD status or slack semantics do not
match. M4 enforces the convex per-RB gamma floor, not an aggregate rate
constraint, so gamma validity and active-user rate-target validity are reported
separately.

The Stage-1 bypass is a **numerical-zero** certificate, not an assertion that
every floating-point deficit is mathematically identical to zero. For each
scheduled pair, the implementation persists the unclipped normalized M3 gamma
margin and deficit, the clipped required `zeta`, and the corresponding required
physical power deficit in watts. The two predicates are:

```text
certificate_exact_zero
    = all unclipped normalized M3 deficits <= 0

certificate_numerical_zero
    = maximum_required_zeta_m3
        <= certificate_zero_slack_tolerance
      and total_required_zeta_m3
        <= certificate_total_zero_slack_tolerance
```

The canonical bypass status is
`certified_numerical_zero_slack_from_m3`, with
`certificate_semantics = numerical_zero_within_configured_tolerance`. The
historical persisted status `certified_zero_slack_from_m3` remains readable but
is not written by new runs. The bypass also requires the existing M3 analog,
PSD, finite-value, unscheduled-zero, and exact physical-power checks. It does
not change either configured tolerance or solver behavior.

When the certificate cannot bypass Stage 1, CLARABEL is the configured primary
solver and SCS is the explicitly configured fallback. Stage 2 likewise uses
CLARABEL first and SCS only through the explicit numerical-error fallback path.
The selected solver, status, elapsed and solver-reported time, iteration count,
fallback use, and available primal residual, dual residual, and gap are
persisted. A residual that the solver does not expose is `null` with
`residual_availability = false`; it is never synthesized as zero. A stage that
was not executed is `not_run`, not an inferred solver success.

## 22.3 Gap schema, effective hash, and calibration boundary

M0-M2 retain `historical_factor_space_realized_gap` version `v1`. M3-M4 use
`covariance_semantic_realized_gap` version `v2` with six RB features:

```text
mean communication covariance gap
maximum communication covariance gap
mean sensing covariance gap
maximum sensing covariance gap
mean normalized one-sided desired-gain loss
mean normalized communication/sensing validity loss
```

These features depend on `W W^H`, not a selected factor column, and are
invariant to equivalent covariance factorizations. Historical serialized rate
fields remain readable. Reoptimized modes additionally persist
`reoptimized_hbf_rate_over_compact_fd_rate`,
`reoptimized_desired_gain_over_compact_fd`,
`covariance_distance_vs_compact`, `sensing_utility_over_compact_fd`, and
explicit `metric_semantics`.

Historical M0-M3 normalized hashes remain readable. Historical weighted-sum
M4 uses `hbf_algorithm_hash_schema = "mode_specific_v2"`. Normalized
object-min-plus-mean M4 uses `mode_specific_v3`; its projection additionally
contains the sensing-objective mode/schema, min and mean weights, reference
epsilon, and required-object policy. The physical configuration hash excludes
these M4 objective settings. Inactive M3 repair weights and the obsolete
finite slack penalty do not alter the M4 effective hash.

Calibration is invalidated when the saved/active effective hash differs, a
nonempty calibration has no saved hash, the gap schema is incompatible, or an
audit prior has a different hash. Invalidation clears mean factors, counts,
residual buffers, safe priors, audit priors, last reference results, and cached
diagnostics, then returns to
`absolute_target_cold_start_after_hash_invalidation`. Restore does not silently
rebuild calibration.

## 22.4 Frozen A2, continuous post-checks, and aggregate semantics

The frozen analog configuration for the completed M4 Tier-1 and held-out
Tier-2 validation is `a2_balanced_robust`, mode
`projection_aware_sensing_robust_fit`, with analog algorithm hash
`50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9`.
It is a slow-timescale analog design. M4 is the corresponding fixed-analog
full-covariance digital backend; neither A2 nor M4 is implied to be suitable
for every fast slot without measured runtime evidence. A2/M4 hashes are frozen
before held-out validation and are not retuned from Tier-2 outcomes.

Every M4 interval exports continuous margins rather than only boolean checks:

```text
minimum raw-covariance gamma margin and normalized gamma margin
minimum factorized-HBF gamma margin and normalized gamma margin
worst scheduled gamma user/RB
minimum active-user rate margin and worst user
raw and factorized physical power-budget margins
covariance-factor power difference and applied consistency tolerance
minimum raw covariance eigenvalue
PSD projection absolute/relative errors
global covariance-factor reconstruction error
desired/interference/sensing/power functional errors
```

Raw covariance gamma is an optimization-domain check. Factorized HBF gamma is
the physically applied check after PSD cleanup and factorization. Raw
covariance physical-budget validity, factorized physical-budget validity, and
covariance-factor power consistency are three distinct predicates. A true
physical-budget predicate cannot substitute for covariance-factor consistency.

Interval aggregate semantics are explicit. Let `status_ok` mean final interval
status is exactly `"ok"`, and `metric_finite` mean the reported metric is finite:

```text
valid_metric = status_ok and metric_finite
```

`status_success_count/fraction`, `finite_metric_count/fraction`, and
`valid_metric_count/fraction` are reported separately. Valid-only statistics
contain only `valid_metric` observations. Failed intervals contribute only the
declared failure value to failure-aware statistics; a finite value saved on a
failed interval does not enter valid-only statistics. Historical audit fields
that were never persisted are reported as `not_recorded`; runtime solver
fields that are unavailable are `null`; downstream stages that did not execute
are `not_run`.

Sensing retention reports `p10_linear`, `p10_lower`, and `p10_nearest` because
the interpolation methods differ for small samples. The empirical gate uses
the declared count of valid intervals above the retention threshold, not an
interpolated p10 substitute. Tier-1 requires 17 of 18 intervals at or above
0.70. Frozen Tier-2 requires at least 90% coverage at 0.70 and no valid ratio
below 0.50.

Final queue departure, queue evolution, service metrics, active-user rate,
sensing utility, and fast reward are authoritative only from the actual
factorized grouped-TTD HBF result. Raw covariance values are diagnostics and
upper/lower comparison quantities; they do not replace the applied HBF result
in reward or queue accounting.

## 22.5 Historical sensing objectives

The historical canonical mode `weighted_sum_illumination` remains available.
For sensing assignment `M_s[b,u]`, pair weight `w[u,b]`, and assigned set
`B_u = {b : M_s[b,u] = 1}`, it maximizes

```text
G_u = sum_{b in B_u} w[u,b] tr(A[u,b] R_x[b])
J_sum = sum_u G_u
```

where `a[u,b]` is the sensing channel, `A[u,b] = a[u,b] a[u,b]^H`,
`R_BB[b] = sum_k C_BB[k,b] + S_BB[b]`, and
`R_x[b] = F_RF[b] R_BB[b] F_RF[b]^H`. A sum can increase by concentrating
power on an already strong object while sacrificing a weak object.

The historical mode `normalized_object_min_mean_illumination` uses a
current-placement hardware-aware reference. With

```text
A_eff[u,b] = F_RF[b]^H A[u,b] F_RF[b]
G_RF[b] = F_RF[b]^H F_RF[b]
rho[u,b] = lambda_max(A_eff[u,b], G_RF[b])
G_ref[u] = P_total max_{b in B_u}(w[u,b] rho[u,b])
q[u] = G_u / (G_ref[u] + sensing_reference_epsilon)
```

`rho[u,b]` is the maximum illumination per unit physical transmit power inside
the fixed analog subspace. It is computed after Hermitian symmetrization by a
tolerance-aware eigendecomposition and whitening of `G_RF[b]`; the ordinary
Euclidean eigenvalue of `A_eff[u,b]` is not a valid replacement when the
analog Gram is non-unitary or singular. Tiny negative numerical eigenvalues
are clipped to zero.

When `sensing_require_all_objects` is true, the required set is every
configured sensing object. The Layer-2 input boundary requires each object to
have at least one assigned RB. Every required `G_ref[u]` must be finite and
strictly above `sensing_reference_epsilon`; missing coverage or an invalid
reference is an explicit failure and never removes an object from the
minimum.

In this historical mode, M4 Stage 2 introduces one scalar `tau`, one affine
constraint per required object, and solves once:

```text
q[u] >= tau for every required u
maximize sensing_min_weight tau
       + sensing_mean_weight mean_u(q[u])
```

Stage 1, communication SINR/gamma and rate semantics, total physical-power
constraint, and solver fallback are unchanged. The legacy path retains its
communication-slack lock and RF-sized PSD cones. The certified Gram-whitened
path removes the redundant zero-slack lock and uses positive-Gram-rank PSD
cones as specified in Section 22.1.1. There is no sensing-floor feasibility
solve in this historical mode.

After covariance factorization, the same object set, pair weights, references,
minimum, and mean are applied to the realized grouped-TTD HBF covariance. This
realized HBF utility is the sensing authority for fast reward, accumulated
cycle sensing, and top reward. `J_sum` remains exported with
`sum_only_baseline` semantics and never enters the normalized-mode reward.
Historical weighted-sum sensing calibration is explicitly incompatible with
the normalized objective and is not silently reused.

This illumination utility is not CRLB, SCNR, detection probability, AoI,
Doppler, or sensing debt. Those quantities are outside this objective and no
scheduler redesign is implied.

## 22.6 Fixed-reference fair absolute sensing objective

Current-placement normalization divides both realized illumination and the
reference by placement-dependent array gain. With orthogonally scheduled
objects, max-min allocation can consequently approach `q_rel[u] = 1/U` for
every placement. The resulting utility is nearly constant and is unsuitable
as a Layer-1 placement signal.

The canonical mode is
`fixed_reference_fair_absolute_illumination`. For every matched predecision
state, it constructs one action-independent reference using:

```text
geometry       = full_aperture_uniform
analog design  = frozen A2
channel state  = same users, objects, frequencies, scatterers, and gains
schedule       = canonical Layer-2 schedule on the reference channel
physical power = P_total
```

The complete object/RB generalized-eigenvalue table and the canonical schedule
are hashed with the state. Candidate placement is absent from this hash. The
stored denominator is

```text
rho_fixed[u,b] = lambda_max(A_eff_fixed[u,b], G_RF_fixed[b])
G_fixed_ref[u] = P_total max_{b in B_fixed[u]}
                         w[u,b] rho_fixed[u,b]
q_abs[u]       = G_u / (G_fixed_ref[u] + epsilon_fixed).
```

This is an action-comparable reference, not a claimed global upper bound;
`q_abs[u] > 1` is valid. The fixed reference may change when the predecision
state or target state changes, but it is identical for all placements evaluated
from one matched state.

The old current-placement quantity is retained as

```text
q_rel[u] = G_u / (G_current_ref[u] + epsilon_fixed).
```

It is not maximized. The Stage-2 formulation remains unchanged and continues
to include the affine fairness constraints

```text
q_rel[u] >= beta_fair mean_v(q_rel[v]),  beta_fair = 0.95.
```

All denominators are constants inside one Stage-2 solve. Assignment masks,
required-object coverage, communication gamma, active-user rate targets, PSD
constraints, and exact Gram-weighted physical power remain unchanged. After
the solve, finite relative-fairness deficits are nonfatal and enter only the
bounded actual-HBF reward penalty in Section 22.6.5.

### 22.6.1 Absolute floor and Stage 2A/2B

When the selected floor is enabled, M4 adds nonnegative slacks

```text
q_abs[u] + xi_floor[u] >= q_floor.
```

The sensing solve is lexicographic:

```text
Stage 2A: minimize sum_u xi_floor[u]
Stage 2B: constrain sum_u xi_floor[u]
          <= Stage2A_optimum + floor_lock_tolerance
          and maximize lambda_min tau_abs
                     + lambda_mean mean_u(min(q_abs[u], q_cap))
          subject to q_abs[u] >= tau_abs.
```

This is not a weighted floor penalty in the optimizer. After actual HBF
factorization, the shared context recomputes the realized utility used by both
fast and top rewards:

```text
U_s_base_HBF = lambda_min min_u(q_abs_HBF[u])
             + lambda_mean mean_u(min(q_abs_HBF[u], q_cap))
             - lambda_floor sum_u xi_floor_HBF[u].
```

The fixed reference, object set, assignment weights, floor, minimum, and mean
are identical in Stage 2 and reward evaluation. Section 22.6.5 subtracts the
bounded relative-fairness penalty from this preserved base utility. Switching
time, movement energy, queue terms, communication QoS, and every communication
reward term are unchanged; no communication-power penalty is added.

### 22.6.2 Candidate recovery and reward authority

Every Stage-2 candidate has the following existing recovery sequence:

```text
primary solve and transformed/original hard postchecks
cold primary retry and the same postchecks, if a hard postcheck failed
configured fallback on the same Gram-whitened problem, if recovery is enabled
```

No candidate proceeds to factorization unless all transformed and original
hard checks pass. A finite relative-fairness miss is exported as a soft
diagnostic and does not trigger the cold retry or fallback. Solver, warm-start
state, status, runtime, iterations, objective, postchecks, and failure reason
are stored separately for every attempt. Solver tolerances are not globally
loosened.

Only actual factorized HBF metrics are reward-authoritative. If factorization
is not reached, `sensing_utility_hbf`, `q_abs_hbf_by_object`, and
`q_rel_hbf_by_object` are null; `actual_hbf_metric_available` and
`actual_hbf_reward_authority_confirmed` are false. A failed top action may
export the mean of its valid intervals as an explicitly labeled diagnostic,
but `top_action_sensing_utility` is null if any required interval is invalid.
Failure penalties remain in total top reward.

### 22.6.3 Power and illumination ownership diagnostics

For each RB, raw covariance and actual HBF diagnostics separately decompose
physical power into communication covariance `sum_k C_BB[k,b]` and dedicated
sensing covariance `S_BB[b]`. For every sensing object they similarly export

```text
G_comm[u]      = sum_{b,k} M_s[b,u] w[u,b]
                 tr(A_eff[u,b] C_BB[k,b])
G_dedicated[u] = sum_b M_s[b,u] w[u,b]
                 tr(A_eff[u,b] S_BB[b]).
```

Communication plus dedicated-sensing components must reconcile with total
power and illumination within tolerance. Ownership is diagnostic only and is
not interpreted as minimum communication-required power.

### 22.6.4 Capped secondary reward scale

The fixed-reference absolute minimum remains uncapped. Improving the weakest
required object must continue to improve both the Stage-2 objective and the
actual-HBF reward. Only the secondary mean tie-breaker is capped. For every
required object, Stage 2 introduces an affine auxiliary variable

```text
0 <= z_abs[u] <= q_abs[u]
z_abs[u] <= q_cap
q_cap = 1.0 by default
```

and maximizes

```text
lambda_min tau_abs + lambda_mean mean_u(z_abs[u]).
```

`q_abs = 1` means matching the canonical full-aperture fixed reference. Raw
`q_abs` is never clipped in diagnostics and values above one remain physically
meaningful. They simply receive no additional secondary-mean credit above the
reference level. After factorization, reward evaluation applies the identical
cap, object set, fixed reference, and weights. The current-placement `q_rel`
quantity remains absent from the base utility and enters only the bounded
penalty in Section 22.6.5.

The absolute-floor implementation is retained for experiments, but the
canonical practical configuration keeps it disabled with a null floor. It is
not used by readiness diagnostics in the current stage.

### 22.6.5 Bounded nonfatal relative-fairness penalty

Candidate acceptance separates the finite relative-fairness diagnostic from
the hard numerical and physical postchecks. A finite miss never sets the raw
candidate invalid by itself, never nulls actual-HBF utility, and never causes
an additional CLARABEL or SCS invocation. Nonfinite `q_rel` remains a hard
numerical failure. Factorization, actual-HBF finite values, PSD reconstruction,
physical power, scheduled gamma, active-user rate, and reward authority remain
fatal checks.

The authoritative factorized-HBF values define

```text
q_rel_mean = mean_u(q_rel[u])
required[u] = beta_fair q_rel_mean
margin[u] = q_rel[u] - required[u]
shortfall[u] = max(required[u] - q_rel[u], 0)
normalizer = max(beta_fair q_rel_mean, 1e-12)
normalized_shortfall[u] = shortfall[u] / normalizer
fairness_deficit = min(max_u normalized_shortfall[u], 1)
lambda_fair = 0.05
fairness_penalty = lambda_fair fairness_deficit
U_s_HBF = U_s_base_HBF - fairness_penalty.
```

The denominator guard defines a finite near-zero-mean case only; it does not
replace or repair nonfinite values. Thus the penalty lies in `[0,0.05]`, and a
fairness-satisfied interval has exactly zero penalty and preserves the previous
base reward. The canonical reward schema is
`fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_lambda_0p05_actual_hbf_v3`.
The identity-coordinate M4 effective hash schema is `mode_specific_v8`, and
checkpoint continuation from the prior whitened `mode_specific_v7` identity
requires an explicit metadata-only migration.
Because this schema change alters candidate acceptance and reward semantics but
not the realized HBF map for previously valid candidates, the migration
translates the stored HBF identity while preserving the scheduler calibration
arrays exactly. Reload verifies a canonical semantic snapshot hash and the
calibration-array hash; it must not silently reset the frozen Layer-2
continuation state.

### 22.6.6 Tiny PSD repair and readiness semantics

PSD acceptance tolerances and repair eligibility limits have different roles.
Acceptance uses the existing absolute, relative, and machine-precision
tolerances. If PSD is the only failed candidate predicate, an independently
owned communication or dedicated-sensing covariance may be repaired only when

```text
-lambda_min <= m4_tiny_psd_repair_abs_limit
-lambda_min / max(1, lambda_max)
    <= m4_tiny_psd_repair_rel_limit.
```

Both repair limits default to `1e-8`; they do not loosen PSD acceptance. An
eligible block is Hermitian-symmetrized, eigendecomposed, and reconstructed
after clipping only negative eigenvalues to zero. Blocks are repaired
independently, with no rescaling and no communication/sensing power transfer.
A material PSD violation is rejected.

Projection is never acceptance by itself. The projected candidate reruns all
transformed and original checks: finite and Hermitian values, original PSD
acceptance, physical power, schedule zeros, hard communication margin,
scheduled gamma, active-user rate, finite relative and fixed-reference sensing
metrics, Gram power identity, communication and sensing trace equivalence, and
ownership reconciliation. Relative fairness is rerun and exported as a
nonfatal diagnostic. Factorization and actual-HBF checks run only after the
hard predicates pass. Non-PSD failures cannot trigger the tiny PSD repair.

Readiness distinguishes fast intervals from top actions. A top action is valid
only when every required fast interval is valid. Four-placement statistics use
an offset only when `compact_left`, `compact_center`,
`full_aperture_uniform`, and `compact_right` are all valid. Formal-three
statistics similarly require the first three placements. Invalid actions and
failed rewards never enter spans or rankings; spans from surviving pairs are
diagnostic only. Training readiness requires at least 95% interval validity,
90% top-action validity, two complete four-placement offsets, a median complete
four span of at least 3%, all valid-interval gamma/rate/power/factorization and
actual-HBF authority checks, and no accepted material infeasibility.

These changes do not alter channel generation, scheduling coverage,
communication SINR or rate targets, communication reward, physical power, M3,
or frozen A2.

### 22.6.7 Scaled sensing epigraph and Phase I

The canonical fixed-reference M4 implementation uses the hash-active
`scaled_scalar_phase1_v1` epigraph. For each required object, let
`A_tilde[u,b]` denote the unnormalized sensing coefficient in Gram-whitened
coordinates and define the deterministic positive scale

```text
s[u] = max(P_total max_b ||w[u,b] A_tilde[u,b]||_2,
           G_fixed_ref[u] + epsilon_fixed,
           G_current_ref[u] + epsilon_fixed).
```

M4 introduces physical illumination `g[u]`, scaled illumination
`g_hat[u]`, and relative illumination `r[u]`. The solver-facing equalities
and epigraph inequalities are

```text
g_hat[u] = sum_b w[u,b] tr(A_tilde[u,b] X_R[b]) / s[u]
g[u]     = s[u] g_hat[u]
r[u]     = s[u] g_hat[u] / (G_current_ref[u] + epsilon_fixed)

g_hat[u] >= ((G_fixed_ref[u] + epsilon_fixed) / s[u]) tau_abs
g_hat[u] >= ((G_fixed_ref[u] + epsilon_fixed) / s[u]) z_abs[u]
0 <= z_abs[u] <= 1.
```

Thus no covariance coefficient matrix is divided by a small fixed or current
reference. Scaling an entire scalar inequality by `s[u]` does not alter its
feasible set. Reconstructed physical `g[u]`, `q_abs`, and `q_rel` are checked
against the original-coordinate definitions after every solve.

Before the full objective, Phase I-A keeps PSD, exact physical power,
schedule-zero structure, scheduled communication margins, and represented
active-user rates hard. It minimizes separate relative-fairness and absolute
floor slacks. The absolute target is the configured canonical floor when that
optional floor is active and zero otherwise; it is not an artificial M3
quality target. A candidate is trustworthy only after transformed and
original-coordinate hard checks and scaled-illumination reconstruction pass.
Zero sensing slack yields the warm-start anchor for the full objective;
material slack is a sensing-feasibility failure.

Phase I-B is diagnostic only. It minimizes a max-normalized-violation
epigraph over sensing fairness, absolute floor, communication margin,
active-user rate representation, and physical power slack while PSD and
structural identities remain hard. Its covariance is never accepted as M4.
Failure to obtain a trustworthy Phase I-A or Phase I-B candidate is reported
as numerical failure, not mathematical infeasibility. The full objective then
uses warm primary, cold primary, and configured cold fallback attempts, with
the unchanged candidate postchecks and tiny-PSD repair limits.

## 23. Communication-only reference

`R_fd_no_sensing` is metric-only: it keeps the joint ISAC communication
covariance fixed and removes `S[b]` from the SINR denominator. It is not an
optimization result. The primary reoptimized communication-only baseline is:

```text
maximize tau
subject to SINR[k,b] >= tau
           same communication assignment
           sum_b tr(C[b]) <= P_total
           S[b] = 0
```

With exactly one communication user per RB, the implementation uses the exact
matched-channel closed form. The historical power-matched no-sensing ablation
is preserved but marked `legacy_ablation_not_rate_optimal=true`; its old loss
labels are not used as scientific scheduling or sensing-coexistence losses.
