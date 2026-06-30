# CODEX_MILESTONES.md

Implement one milestone at a time. Do not start a later milestone until the current milestone tests pass.

## Milestone 0 - Project skeleton and setup

### Goal

Create the repository structure and basic dependency files.

### Commands on Windows PowerShell

```powershell
mkdir isac_fas_sim
cd isac_fas_sim
git init
mkdir configs, core, channels, policies, solvers, envs, train, tests, docs
mkdir docs\reference
New-Item core\__init__.py -ItemType File
New-Item channels\__init__.py -ItemType File
New-Item policies\__init__.py -ItemType File
New-Item solvers\__init__.py -ItemType File
New-Item envs\__init__.py -ItemType File
New-Item train\__init__.py -ItemType File
New-Item tests\__init__.py -ItemType File
```

### Files

```text
AGENTS.md
README.md
pyproject.toml
configs/default.yaml
docs/FORMULATION.md
docs/CODEX_MILESTONES.md
docs/CHANNEL_IMPLEMENTATION.md
```

### Acceptance criteria

- The repository imports local packages.
- `pytest` can run even before tests are added.

---

## Milestone 1 - Config and data structures

### Files

```text
core/config.py
core/types.py
tests/test_types_and_config.py
configs/default.yaml
```

### Required dataclasses

```text
SystemConfig
TopAction
PortConfig
ChannelBatch
CSISummaryFeatures
ScheduleAction
FDResult
FDFactorResult
HBFResult
FastMetrics
CycleResult
```

### Required fields in SystemConfig

```text
num_rb
num_users
num_objects
num_fa
num_candidate_ports
num_active_ports_per_fa
num_active_ports
num_rf_chains
rb_frequencies
rb_bandwidth
p_max
duration_min
duration_max
fa_length_lambda
wavelength
movement_speed
movement_power
data_time
pilot_time
noise_power_comm
noise_power_sensing
g_max
u_max
reference_power
reward_lambda_rate
reward_lambda_switch_power
reward_lambda_switch_delay
epsilon
```

### Acceptance criteria

- `num_active_ports = num_fa * num_active_ports_per_fa` is validated.
- `TopAction.port_indices` has shape `[N_f,L]`.
- `TopAction.duration` lies in `[duration_min, duration_max]`.
- `CSISummaryFeatures` contains `g_c`, `g_s`, `rate0_c`, `scnr0_s`, `rho_cc`, `rho_cs`, `rho_ss`.

Run:

```bash
pytest tests/test_types_and_config.py
```

---

## Milestone 2 - Discrete ports and switching cost

### Files

```text
core/ports.py
core/timing.py
tests/test_ports.py
```

### Required functions

```python
validate_port_indices(port_indices, config) -> None
repair_or_raise_invalid_ports(port_indices, config) -> np.ndarray
index_to_coordinate(port_indices, config) -> np.ndarray
compute_matching_movement(previous_indices, current_indices, config) -> dict
compute_switching_cost(previous_indices, current_indices, config) -> dict
```

### Rules

- Candidate ports are discrete.
- Python indices are zero-based.
- Matching between previous/current active ports on each FA uses Hungarian matching.
- `E_sw = sum_i (P_u_i/u_i) * D_sum_i`.
- `tau_sw = max_i D_max_i/u_i`.

### Tests

1. Identical ports give zero energy and zero delay.
2. Single-port movement distance is index difference times `Delta_d`.
3. Multi-port movement is permutation invariant.
4. Repeated port indices are invalid.
5. Out-of-range port indices are invalid.
6. Positive movement gives finite positive energy/delay.

---

## Milestone 3 - Frequency-selective near-field channel

### Files

```text
channels/geometry.py
channels/wideband_nearfield.py
tests/test_channels.py
```

### Requirements

Return `ChannelBatch` with:

```text
h [K,B,N_a]
a [U,B,N_a]
H [K,B,N_a,N_a]
A [U,B,N_a,N_a]
```

Use the deterministic channel model in `docs/CHANNEL_IMPLEMENTATION.md`.

### Tests

1. Shape checks.
2. Gram matrices equal outer products.
3. Changing ports changes CSI.
4. Changing user position changes CSI.
5. Nonzero delay spread creates RB-dependent CSI.
6. No NaN/Inf.

---

## Milestone 4 - CSI summary features and heuristic scheduler

### Files

```text
policies/feature_extractors.py
policies/csi_aware_scheduler.py
tests/test_scheduler.py
```

### Required functions/classes

```python
extract_csi_summary_features(h, a, sigma2_user, sigma2_sensing, p0, eps) -> CSISummaryFeatures
```

```python
class HeuristicCSIAwareScheduler:
    def schedule(self, csi, q_buf, rate_violation, sensing_history) -> ScheduleAction
```

### Tests

1. Feature shapes are correct.
2. No NaN/Inf.
3. Diagonals of `rho_cc` and `rho_ss` are zero.
4. Masks have shapes `[B,K]` and `[B,U]`.
5. No RB exceeds `g_max` or `u_max`.
6. Stronger controlled user channel is selected.
7. Highly correlated users are penalized when a low-correlation alternative exists.
8. Communication-sensing compatible object receives higher score.

---

## Milestone 5 - FD covariance SDP solver

### Files

```text
solvers/fd_sdp.py
tests/test_fd_sdp.py
```

### Requirements

Implement active-transmission covariance SDP with Hermitian PSD variables.

Every trace term in CVXPY must use:

```python
cp.real(cp.trace(...))
```

Forbidden in this solver:

```text
tau_sw
E_sw
eta_wall
cycle_time
```

### Tests

1. Small problem solves.
2. Matrices are Hermitian.
3. PSD eigenvalues are nonnegative within tolerance.
4. Power constraint is satisfied.
5. Communication SINR denominator includes inter-user and sensing interference.
6. Sensing objective uses total covariance.
7. No switching cost enters the solver.

---

## Milestone 6 - Covariance factorization and FD-only metrics

### Files

```text
solvers/covariance_factor.py
core/metrics.py
tests/test_factor_and_metrics.py
```

### Requirements

- Factorize FD covariances by EVD.
- Preserve column slices by user and sensing part.
- Evaluate active SINR, active rate, active sensing score, wall-clock averages.
- Active metrics do not include switching delay.
- Wall-clock metrics use `T_data/T_cycle`.

### Tests

1. Factorization reconstructs covariance.
2. Active rate is unchanged when `tau_sw` changes.
3. Wall-clock average rate decreases when `tau_sw` increases.
4. Sensing score includes communication covariance.
5. Column slices reconstruct communication and sensing covariance separately.

---

## Milestone 7 - Protocol environment without HBF

### Files

```text
envs/protocol_env.py
main_debug_pipeline.py
tests/test_protocol_env.py
```

### Requirements

Implement:

```python
class ProtocolEnv:
    def reset(self) -> None
    def get_top_state(self):
    def step_top(self, top_action: TopAction) -> CycleResult
```

`step_top` performs one complete slow epoch with FD-only implemented factors.

### Tests

1. `step_top` returns finite reward.
2. Duration controls number of fast transmissions.
3. Switching cost occurs once per slow epoch.
4. Movement is penalized in reward.
5. Larger duration amortizes switching delay.
6. Active metrics remain independent of switching delay.

---

## Milestone 8 - HBF approximation

### Files

```text
solvers/hbf_als.py
tests/test_hbf.py
```

### Requirements

Implement fixed-analog LS first:

```text
F_BB,b = (F_RF^H F_RF)^dagger F_RF^H W_fd,b
```

Then normalize power and preserve column slices.

Optional later extension:

- alternating minimization;
- constant-modulus phase projection;
- TTD delay projection.

### Tests

1. Output shapes match FD factors.
2. Power constraint is satisfied.
3. Approximation error is finite.
4. Metrics work with HBF factors.
5. Protocol environment runs with HBF enabled.

---

## Milestone 9 - Neural policies

### Files

```text
policies/top_port_manager.py
policies/neural_scheduler.py
train/train_top_smdp.py
train/train_scheduler.py
tests/test_policies_smoke.py
```

### Top manager

Input: top state without current selected-placement CSI.

Output:

```text
masked categorical port-index distributions
categorical duration distribution
```

No continuous-port actor.

### Neural scheduler

Input:

```text
user/object/RB features
CSISummaryFeatures
history
```

Output:

```text
logits_c [B,K]
logits_s [B,U]
```

Decode by top-`g_max` and top-`u_max` per RB.

### Tests

Smoke tests only. No benchmark training required.
