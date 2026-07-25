# Layer-1 Identity-v8 Update 5

## Classification

`PASS_IDENTITY_UPDATE5`

This is a single-update continuation smoke. It does not establish convergence
or policy improvement, and it does not authorize Update 6 or long training.

## Provenance

- Source branch: `codex/stable-stage2-basis-production`
- Source commit: `a442558038a9eb7fd2ec156b633da7f6449e9466`
- Publication branch: `codex/identity-stage2-update5`
- Explicit source learner:
  `runs/layer1_continuous_16rf/20260724_stage2_production_basis_stability/checkpoint_004_identity_migrated`
- Run:
  `runs/layer1_continuous_16rf/20260725_identity_stage2_update5_retry05`
- New learner:
  `runs/layer1_continuous_16rf/20260725_identity_stage2_update5_retry05/checkpoint_005`
- Production basis: `identity_zero_slack`
- Effective M4/HBF hash:
  `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`
- HBF schema: `mode_specific_v8`
- Realized-gap schema: `v2`
- Physical implementation tree hash at execution:
  `64d2dc4c01a4746cb8de2c509f80aa148924df4ef4d2671df9641d4898ea735a`

The source checkpoint passed all explicit-selection checks. Actor and critic
counters were 4/4, all parameters and optimizer states were finite, the
rollout was empty with 16 previously consumed transitions, and all Python,
NumPy, policy, environment, and scheduler continuation states were present.

| Source file | SHA-256 |
|---|---|
| actor | `2b99de6ef2cd6aff46d63ac2c6d32c1805b1c504dadfd8567893fd034fda9a0a` |
| critic | `227707051a532850bed7d88a34152e34f07209e0853c25c771572997812645db` |
| metadata | `91db66c0d5fd44d435b84a73bffde88e51248a1be06b1aa904fcbaf9180e31d1` |
| state | `c6ac2a73eaef578bdc1a76eebc597c2fec82e7eda2ee8948f2625820f34520b9` |

## Historical Checkpoint Protection

The unrelated checkpoint at
`runs/layer1_continuous_16rf/20260723_terminal_solver_failure_update5/checkpoint_005`
was fingerprinted but never loaded as a learner or used as output. Its complete
before/after fingerprint hash was identical:
`a1bd0d10bf9f34d8a13187a75809b0ae670eb31deaaa2082c0e8b709232cb4be`.
All four protected file hashes and sizes are recorded in the companion JSON.

## Matched Evaluations

All pre- and post-update states used two fast intervals, identity-v8 on every
interval, one normal Stage-2 solve per interval, zero retry/fallback, complete
PSD/power/gamma/rate/factorization/HBF-authority checks, and zero invalid-log2
warnings.

| Stage | State | Reward | Sensing utility | Mean rate (bps) | Per-RB max fractions | Valid |
|---|---:|---:|---:|---:|---|---|
| pre | 2 | 0.117830499 | 0.126322931 | 102,008,062.26 | 0.258614, 0.287494 | yes |
| pre | 1 | 0.261943049 | 0.271062215 | 73,583,047.10 | 0.261869, 0.275749 | yes |
| post | 2 | 0.121397842 | 0.130369897 | 80,207,097.35 | 0.287499, 0.287500 | yes |
| post | 1 | 0.261914808 | 0.270569421 | 94,567,076.71 | 0.262989, 0.275747 | yes |

The companion JSON records both intervals' q_abs and q_rel vectors, action and
placement hashes, total HBF power, and hashes of the full 16-RB power vectors.
Total HBF power was within `[0.999999992972, 0.999999998348]` W for all eight
matched intervals. Reward movement alone is not interpreted as improvement.

## Fresh Rollout

| Index | Global step | Stay | Duration | Reward | Mean rate (bps) | Transition hash |
|---:|---:|---|---:|---:|---:|---|
| 0 | 16 | yes | 2 | 0.199205557 | 57,188,067.48 | `02c1dce4cd96100b1a10955b7bf8a0d99301c6ee681dec762f15b9c4c8621485` |
| 1 | 17 | no | 2 | 0.218619480 | 68,683,373.06 | `728b0ae1c8a90a281396ac1a7351be9a44178833b0c1d34213797b077d8269da` |
| 2 | 18 | yes | 2 | 0.214082690 | 123,989,359.25 | `e8505a77026f4e806e5a61c6fd014855d8f4e304a3b8b7619b0c11a1babd3cfe` |
| 3 | 19 | no | 2 | 0.229115056 | 84,701,006.47 | `173a713d5d5abb891b93ccb9fa5374a877ea04efca6e49afb8c5197cda1d6b2a` |

The integrity gate proved four samples, four rollout entries, four unique
hashes, one checkpoint-004 actor/critic identity, no prior overlap, no mixed
policy, no replacement, no discard, no reuse, and no prior consumption.
Duration was externally fixed to 2 and the duration-head policy gradient was
masked. All four transitions were consumed exactly once.

## Identity And Solver Audit

- Valid normal fast intervals: 16
- Normal canonical Stage-2 solves: 16
- Separately tagged switching-service Stage-2 solves: 3
- Total solver attempts across all solver phases: 117
- CLARABEL SVD exceptions: 0
- Stage-2 retries: 0
- Stage-2 fallbacks: 0
- Invalid candidates: 0
- Accepted invalid covariances: 0
- Unknown/fatal advisories: 0/0
- Invalid numerical warnings: 0
- Known `cvxpy_solution_may_be_inaccurate` advisories: 19
- Mean/maximum Stage-2 runtime per normal interval: 20.9795/26.4701 s

Every known advisory was paired with passing raw covariance, physical power,
gamma, active-user rate, factorization, finite-metric, and actual-HBF-authority
checks. Switching/service time is reported as full protocol work, not queue
bookkeeping.

## Update 5

Duration-aware returns were
`[3.459747146, 3.351583050, 3.213807833, 3.070165454]`. The existing trainer
executed one critic step followed by one actor step.

| Metric | Value |
|---|---:|
| Actor loss | 0.110843303 |
| Critic loss | 0.097549982 |
| Entropy | 0.583936496 |
| Actor gradient norm | 2.096259857 |
| Critic gradient norm | 3.931647315 |
| Position-head gradient norm | 0.270206988 |
| Position-trunk gradient norm | 0.000451213168 |
| Stay-head gradient norm | 0.585993212 |
| Duration-head gradient norm | 0.0 (masked) |
| Actor parameter delta | 0.0150767732 |
| Critic parameter delta | 0.234835184 |
| Position-head parameter delta | 0.00126483724 |
| Position-trunk parameter delta | 0.00693549167 |

Actor and critic counters advanced exactly 4 -> 5. Parameters, gradients,
losses, and optimizer states were finite, and both the position-trunk gradient
and parameter delta were nonzero.

## Checkpoint Reload

The new checkpoint contains actor/critic counters 5/5 and an empty rollout
with total-consumed count 20. A fresh Python process matched all checkpoint
file hashes, parameter and optimizer hashes, RNG states, scheduler calibration,
provenance, identity-v8 metadata, and semantic environment snapshot hash:
`e3043eca20c400f1cb1bb8be6552ce22410125219411a73f42d2b68b4307e880`.

The initial read-only worker used a raw pickle-layout continuation hash, which
is sensitive to object alias layout after deserialization. The rerun replaced
only that audit with the checkpoint module's value-semantic full-snapshot hash;
saved, expected, and loaded hashes were identical. The rerun repeated no
rollout, GAE, optimizer step, or checkpoint write.

## Fairness And Runtime

All 16 intervals had zero relative-fairness deficit and zero fairness penalty.
Fairness caused zero reward reduction, retry, fallback, or solver invocation.

| Component | Seconds |
|---|---:|
| Pre-update matched evaluation | 662.241 |
| Fresh rollout collection | 1,318.372 |
| Channel generation (rollout) | 0.443 |
| Layer-2 scheduling (rollout) | 0.825 |
| Existing Phase-I/1A work (rollout) | 53.202 |
| Stage-2 solves (rollout) | 183.711 |
| HBF factorization (rollout) | 0.363 |
| Actual-HBF validation (rollout) | 0.183 |
| Switching/service processing (rollout) | 235.147 |
| Reward assembly (rollout) | 0.003 |
| GAE + critic/actor update | 0.030 |
| Checkpoint save | 0.342 |
| Successful reload + post matched recovery | 701.800 |

## Validation

- Pytest: 579 collected, 575 passed, 0 failed, 4 skipped, 0 expected failures,
  3 warnings.
- Focused final closeout suite: 15 passed.
- Python compilation/import checks: passed.
- `git diff --check`: passed.

The pytest warnings were one expected CVXPY inaccuracy warning, one CVXPY
nested-list construction warning, and one deliberately generated synthetic
invalid-log2 warning in the warning-capture test. They are distinct from the
simulation audit's zero invalid numerical warnings.

## Limits

- This executed exactly one persisted Update 5 in the final run.
- No transition package from any prior failed/partial run was consumed.
- No solver formulation, tolerance, retry budget, fallback, reward, channel,
  scheduler, queue, switching, factorization, or policy architecture changed.
- Update 6 was not attempted and is not authorized.
- No convergence or policy-improvement claim is made.
