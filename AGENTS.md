# AGENTS.md

You are implementing a research simulation codebase named `isac_fas_sim`.

Read this file and `docs/FORMULATION.md` before writing code.

## Source-of-truth order

1. `docs/FORMULATION.md` is the implementation source of truth.
2. `docs/CODEX_MILESTONES.md` defines the implementation order and acceptance criteria.
3. `docs/CHANNEL_IMPLEMENTATION.md` defines the first channel model.
4. `docs/reference/corrected_variable_timescale_isac_model.pdf` is a mathematical reference only.

If the reference PDF conflicts with `docs/FORMULATION.md`, follow `docs/FORMULATION.md`.

## Non-negotiable modeling rules

### Rule 1: top action is discrete

The first implementation uses discrete candidate-port indices.

Do not implement a continuous-port actor in the first version.

The top action is:

```python
TopAction.port_indices  # int array with shape [N_f, L]
TopAction.duration      # int scalar D_tau
```

Definitions:

- `N_f`: number of fluid antenna units.
- `L`: number of simultaneously active ports per FA.
- `N`: number of candidate ports per FA.
- Python port indices are zero-based: `0, ..., N-1`.
- Mathematical port indices are one-based: `1, ..., N`.

### Rule 2: top manager cannot use current selected-placement CSI

The top manager runs before the current port configuration is selected.
Therefore, it cannot use `h[k,b,:](Q_tau)` or `a[u,b,:](Q_tau)` as input.

### Rule 3: Layer-2 scheduler can use CSI summary features

After `Q_tau` is selected, movement is complete, and pilots are received, selected-placement CSI is available.
The CSI-aware scheduler can use compressed CSI summary features.

The scheduler must not directly consume full complex CSI vectors in the first implementation.
Do not feed `Re(h)`, `Im(h)`, `Re(a)`, or `Im(a)` directly into the scheduler network.

### Rule 4: full CSI is still used by physical-layer modules

The FD SDP solver, covariance factorization, HBF evaluator, and metrics use full complex CSI.
Do not replace physical-layer optimization with summary features.

### Rule 5: switching cost is protocol-level only

`tau_sw`, `E_sw`, `eta_wall`, and `cycle_time` must not appear inside:

```text
active SINR
active SCNR
active-transmission rate
FD objective
FD SINR threshold
```

They are used only for:

```text
wall-clock average rate
wall-clock sensing utility
energy accounting
top-manager reward
```

### Rule 6: FD optimization is covariance-level

Do not assume communication covariance `C_{k,b}` is rank-one.
Communication SINR includes inter-user communication interference and dedicated sensing covariance interference.
Sensing uses total covariance as useful illumination:

```text
R_x,b = sum_k C_{k,b} + S_b
```

### Rule 7: CVXPY complex traces must be real-wrapped

When implementing the SDP in CVXPY, write:

```python
cp.real(cp.trace(H @ C))
```

Do not place complex-valued trace expressions directly inside objectives or inequalities.

## Work style

- Implement one milestone at a time.
- Add tests before moving to the next milestone.
- Run the milestone-specific pytest command.
- Do not start RL until the deterministic pipeline passes.
- Do not start HBF until FD-only metrics work.
- Do not optimize large-scale performance before small tests pass.
