# Terminal Solver-Failure Update 5

## Classification

`PASS_TERMINAL_SOLVER_FAILURE_UPDATE5`

The exhausted finite-input solver-failure contract passed its exact saved
replay and unit tests. Four entirely fresh checkpoint-004 actions entered the
Update-5 rollout exactly once, one critic step and one actor step executed,
checkpoint 005 independently reloaded, and both fixed post-update matched
states passed every hard gate. Update 6 and Update 7 were not attempted.

## Provenance

- Required source branch: `codex/soft-fairness-updates-5-6`
- Required source commit:
  `4540d52762eeb97e8e03c26530225c2bcbce3f02`
- Publication branch: `codex/terminal-solver-failure-update5`
- Historical failed-run implementation hash:
  `f65f655cc232ced76b5f75b71b748d9e514b099bf8483f1d49273049fe3f497f`
- Checkpoint-005 training source-tree hash:
  `4708fc13e166230b0e0ec11831983ac94159ce7d06c9818f8268343680df222b`
- Final closeout source-tree hash:
  `2ea08d9e56909cdccb931efd19dcf5cc073f5d1078efa2a03e905f980f5ef416`
- Final publication commit: the commit containing this report; its exact local
  and remote hash is recorded after publication because a commit cannot
  contain its own hash.

The checkpoint provenance embeds the training implementation identity,
source commit, reward contract, M4 identity, terminal schema, four transition
hashes, batch hash, and rollout-consumption metadata.

## Terminal Contract

The explicit outcome is `solver_failure_terminal`, schema
`solver_failure_terminal_v1`. It is available only after finite, Hermitian,
hash-consistent solver inputs exhaust the already configured solver sequence
and no candidate passes the unchanged hard postchecks.

Its semantics are:

- `terminated = true`, `truncated = false`;
- next-value bootstrap and discount-to-next-value are zero;
- fixed smoke-test penalty `r_solver_failure = -0.10`;
- no actual-HBF metric or reward authority is claimed;
- no invalid covariance or HBF is treated as executed;
- the sampled action enters the on-policy rollout exactly once;
- no solver, retry, fallback, optimization problem, or solver budget is added.

For failure at fast interval `j`, the transition return is

```text
sum(i=0..j-1, gamma_fast^i * r_valid_i)
    + gamma_fast^j * (-0.10)
```

After terminalization, the environment is restored to its exact pre-action
snapshot. The policy RNG remains at its post-sampling state, so collection can
continue without sampling the same failed action from a rewound RNG. GAE never
bootstraps across this episode boundary.

Nonfinite inputs, corrupt checkpoints, inconsistent hashes, shape/index/code
invariants, unknown warning categories, and implementation exceptions outside
the solver/candidate-validation path remain run-level numerical/safety
failures.

## Historical Replay

The saved global-step-18 package was audited offline; no solver or optimizer
was rerun.

- Package solver records before/after audit: `13 / 13`
- Failed fast interval: `1`
- Valid interval-0 reward: `0.2946102813700049`
- Terminal penalty: `-0.10`
- `gamma_fast`: `0.99`
- Composed diagnostic return:
  `0.2946102813700049 + 0.99 * -0.10 =
  0.19561028137000488`
- CLARABEL: stored `PanicException`, `SVD(1)`
- SCS fallback: stored `optimal_inaccurate`, rejected by PSD and physical-power
  postchecks
- Stored failed stage-2 attempt time: `486.4539583 s`
  (`8.6403547 s` CLARABEL plus `477.8136036 s` SCS)
- Invalid-log2/domain warnings: `0`
- Fairness as failure cause: false
- Added solver calls: `0`
- Inserted into fresh training rollout: false

This terminal replay is diagnostic only because the environment outcome
contract changed after the historical failure.

The two historical successful controls also remained unchanged:

| Control | Reward | Solver records | Fairness penalties | Hard gates |
|---|---:|---:|---|---|
| old transition 0 | 0.1992054797 | 12 | 0, 0 | pass |
| old transition 1 | 0.2203251578 | 18 | 0, 0 | pass |

## Fresh Update 5

All four actions came from independently reloaded checkpoint 004 under fresh
policy RNG seed `50505`. None of the two old partial actions or transition
hashes was reused.

| Offset | Global step | Outcome | Reward |
|---:|---:|---|---:|
| 0 | 16 | `normal_hbf_success` | 0.1992054797 |
| 1 | 17 | `normal_hbf_success` | 0.2714345110 |
| 2 | 18 | `normal_hbf_success` | 0.2267521937 |
| 3 | 19 | `normal_hbf_success` | 0.2229251661 |

- Fresh normal transitions: `4`
- Fresh terminal solver-failure transitions: `0`
- Fresh terminal-failure rate: `0`
- Sampled actions inserted exactly once: `4 / 4`
- Actions discarded or selectively resampled: `0`
- Transitions consumed exactly once: `4 / 4`
- Historical replay used for training: false
- Mean fresh reward: `0.2300793376`

The absence of a fresh terminal outcome does not bypass contract validation:
the exact historical failure, interval-0/interval-1 return formula, reset
kernel, RNG semantics, zero bootstrap, rollout insertion, and no-extra-solve
rules are covered by replay and tests.

## Optimizer

Exactly one critic step followed by one actor step.

| Metric | Value |
|---|---:|
| Actor loss | 0.2614577276 |
| Critic loss | 0.1198593253 |
| Actor total gradient norm | 4.6038926433 |
| Critic total gradient norm | 4.2989126176 |
| Position-head gradient norm | 0.2948085991 |
| Position-trunk gradient norm | 0.0015806600 |
| Stay-head gradient norm | 1.2974850360 |
| Duration-head gradient norm | 0 |
| Position-head parameter delta L2 | 0.0013507546 |
| Position-trunk parameter delta L2 | 0.0090855565 |
| Actor parameter delta L2 | 0.0188814897 |
| Critic parameter delta L2 | 0.2354406904 |
| Policy entropy | 0.5842385780 |

Position-trunk gradient norms by layer were `0.0011276363`
(`position_global_weight`), `0.0001488609` (`position_global_bias`),
`0.0010799383` (`position_fa_weight`), and `0.0001962040`
(`position_fa_bias`). The duration head was intentionally masked and unchanged.
All losses, gradients, parameters, and optimizer states were finite.

The initial closeout audit queried the terminal schema in an absent top-level
metadata `trainer_state`; the schema was correctly persisted in checkpoint
provenance and the state sidecar. Correcting that lookup required no training
rerun. The losses were recovered for reporting by checkpoint-004 forward
evaluation over the immutable saved rollout, with zero optimizer steps.

## Checkpoint 005

- Actor counter: `4 -> 5`
- Critic counter: `4 -> 5`
- Rollout size after consumption: `0`
- Total consumed transitions: `20`
- Actor parameters:
  `0bcffdf47bfa56bff1f1e77f04fa325f71a091c1b533d1645a6a8c852f92b35c`
- Critic parameters:
  `2ccd3c0453b4ca3cc4b268f4f9e33d3d346ee985a11f57620e0be1c966b923fa`
- Checkpoint provenance:
  `d2fc282540f290afb32e75139e63fa6c94314fdd597d172f983159b0dca20470`
- Terminal schema in metadata provenance: pass
- Terminal schema in state sidecar: pass
- Reward schema: pass
- M4 hash/schema: pass
- RNG state and environment snapshot: present
- Independent reload: pass

Checkpoint 005 is the latest valid checkpoint. Checkpoint files remain local
run artifacts and are not committed.

## Matched Safety

The same frozen states were evaluated before and after Update 5. Every row had
gamma fraction `1`, active-user rate fraction `1`, valid factorization,
authoritative actual-HBF metrics, valid raw/actual power, and all hard gates
passing.

| State | Checkpoint 004 reward | Checkpoint 005 reward | Post solver records | Post Phase-I intervals | Post fallback | Post advisories |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.1175618044 | 0.2305922561 | 12 | 2 | 0 | 2 |
| 1 | 0.2616532748 | 0.2649638962 | 12 | 2 | 0 | 2 |

The mean matched reward changed from `0.1896075396` to `0.2477780761`.
A matched reward decrease was not a hard gate, and these two smoke states do
not justify a policy-improvement claim.

## Cost And Fairness

Fresh rollout only:

- Solver-attempt audit records: `60`
- Primary stage-2 attempts: `8`
- Phase-I interval invocations: `8`
- Phase-I solve attempts: `16`
- Existing retries/fallbacks: `0`
- CVXPY advisories: `10`, all
  `cvxpy_solution_may_be_inaccurate`
- Invalid-log2/domain warnings: `0`
- Unsuccessful solver-attempt time: `0`
- Terminal-composition time/penalty in fresh rollout: `0 / 0`
- Solver calls added by terminal contract: `0`
- Solver calls attributable solely to fairness: `0`

Across pre-matched, fresh rollout, and post-matched diagnostics:

- Solver-attempt audit records: `114`
- Primary stage-2 attempts: `16`
- Phase-I interval invocations/solve attempts: `16 / 32`
- Existing retries/fallbacks: `0`
- Advisories: `19`, all mapped and nonfatal
- Invalid numerical warnings, unseen categories, mapping failures: `0 / 0 / 0`
- Fairness intervals: `16`
- Fairness deficit and penalty min/median/mean/max: all `0`
- Fairness reward reduction: `0`

A terminal solver failure is an environment outcome and is never presented as
an authoritative HBF solution.

## Runtime

- Historical package audit: `0.5570793 s`
- Pre-update matched evaluation: `950.1784238 s`
- Fresh rollout collection: `1735.6961814 s`
- Optimizer: `0.0422368 s`
- Checkpoint save/reload: `0.8563655 s`
- Original Update-5 run through reload audit: `2694.5319913 s`
- Post-update matched evaluation: `706.5011475 s`
- Post-matched closeout total: `709.5704546 s`
- Training plus post-matched closeout: `3404.1024459 s`

The post-matched result bundle is atomic and reusable. Subsequent report-only
refreshes execute no solver or optimizer.

## Verification

- Terminal-contract module: `14 passed`, `0 failed`, `0 skipped`,
  `0 xfailed`
- Focused invocation: `234 passed`, `1 artifact-dependent missing-input
  failure`, `0 skipped`, `0 xfailed`
- Established legacy HBF/partial-service subset: `62 passed`, `0 failed`,
  `0 skipped`, `0 xfailed`
- Modified-module compilation/import checks: passed
- `git diff --check`: passed with line-ending conversion notices only

The focused failure requires the absent local artifact
`runs/layer1_continuous_16rf/20260715_rate_decomposition_and_calibration/
power_consistent_user_rate_feasibility_results.csv`. It is not counted as a
pass, was not regenerated, and is unrelated to the modified terminal-contract
path. Counts are per invocation and overlap.

## Limitations

- The terminal penalty `-0.10` is a fixed initial smoke-test value and was not
  tuned.
- A fresh terminal failure did not occur in this four-transition batch.
- This smoke test does not establish convergence.
- This smoke test does not establish general policy improvement.
- Update 6 and Update 7 were not attempted.
