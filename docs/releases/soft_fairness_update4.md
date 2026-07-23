# Soft Fairness And Layer-1 Update 4

Primary classification: `PASS_SOFT_FAIRNESS_UPDATE4`.

This is a bounded continuation smoke from checkpoint 003. It does not establish
convergence or policy improvement.

## Contract

Finite relative-sensing-fairness misses are now soft diagnostics. The
authoritative factorized-HBF base utility is reduced by
`0.05 * capped_max_normalized_shortfall`. The penalty is bounded in `[0, 0.05]`.
Nonfinite relative sensing and all PSD, physical-power, gamma, active-user
rate, factorization, and actual-HBF-authority checks remain fatal.

The Stage-2 formulation, solver budgets, Phase-I programs, and recovery order
are unchanged. A fairness-only miss does not trigger a cold retry, SCS
fallback, or any additional optimization problem.

| Identity | Value |
| --- | --- |
| Source commit | `39acca856dd4cd18433557531deefef33295a87c` |
| Run source tree | `6345faca3728e0adab2555b6c0355da6003ac1a2f68528f2fd84d0ae17f3081b` |
| Reward schema | `fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_lambda_0p05_actual_hbf_v3` |
| M4 schema | `mode_specific_v7` |
| M4 hash | `61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae` |

The checkpoint-003 migration translated only the acceptance/reward HBF
identity. Scheduler calibration values were preserved with matching source and
target hash
`0293fdca3c1dd0064db126cae6eb60e7d16d0601810fb0933c59f60255535da5`,
and ordinary reload passed a semantic environment-snapshot check.

## Exact Replay

The saved global-step-12 action, RNG state, placement, physical state, channel,
and both saved schedules matched. Saved schedules were consumed exactly once
for this historical reconstruction; the live scheduler matched interval 0 and
diverged after interval 0 became newly valid, so the recorded interval-1
schedule was used as required by the replay contract.

Both intervals accepted their primary Stage-2 candidate with one candidate
attempt, no cold retry, no fallback, and zero fairness-only extra solver calls.
All hard raw and actual-HBF checks passed with gamma and active-user rate
fractions equal to 1.

The former failure had:

- `q_rel = [0.23749984053857007, 0.23749984054774845,
  0.2874998070423881, 0.2374998405337755]`;
- mean `q_rel = 0.24999983216562052`;
- minimum fairness margin `-2.3563984097307866e-11`;
- deficit `9.921684175454772e-11`;
- penalty `4.960842087727386e-12`;
- base/penalized utility
  `0.1947810524223044 / 0.19478105241734356`.

The fairness-satisfied saved control had zero deficit and penalty with unchanged
base utility. The independent historical near-placement control also passed
all hard checks. Invalid-log2 warnings were zero.

## Update 4

Four fresh sequential on-policy transitions were collected from an independent
checkpoint-003 reload and consumed once. The historical replay and controls
were not used for training. Duration remained forcibly executed as 2 and the
duration-head policy-gradient term remained masked.

| Global step | Reward before penalty | Reward after penalty | Missed intervals |
| ---: | ---: | ---: | ---: |
| 12 | 0.18822805907468598 | 0.18822805907272394 | 1/2 |
| 13 | 0.23030920840455474 | 0.23030920840455474 | 0/2 |
| 14 | 0.23530371906832112 | 0.23530371906832112 | 0/2 |
| 15 | 0.27178049660697406 | 0.27178049660697406 | 0/2 |

One of eight fresh intervals missed fairness. All eight invoked the existing
scaled-epigraph Phase I, certified zero slack, and directly accepted the
primary Phase-II candidate without cold retry or fallback.

Actor loss was `-0.17104639345526856`; critic loss was
`0.12543386761195277`. Actor/critic total gradient norms were
`3.0819377160925465 / 4.451834583872099`. Position-head,
position-log-std, and position-trunk norms were
`0.25317512937046993`, `0.02053345511635333`, and
`0.0009705211095287607`. The masked duration-head norm was zero.
Actor/critic parameter deltas were
`0.020618753181700665 / 0.2358775808731605`.

Counters advanced exactly from 3 to 4. Checkpoint 004 independently reloaded
with an empty rollout and matching actor, critic, optimizer, RNG, reward-schema,
M4, provenance, and environment state.

## Safety And Runtime

Two post-update matched evaluations passed. Their top rewards were
`0.11756180440817206` and `0.26165327476728045`; both had gamma/rate
fractions 1, valid raw and factorized power, valid factorization, authoritative
finite actual-HBF sensing metrics, and zero invalid-log2 warnings.

The focused and legacy suites passed `123` and `62` tests. Five captured CVXPY
inaccuracy advisories occurred; none was an invalid-log2 warning. Total wall
time was `3701.922402600001` seconds on Python 3.12.3, NumPy 1.26.4,
SciPy 1.13.1, and CVXPY 1.6.5 with CLARABEL, SCIPY, and SCS installed.

Local full report:
`runs/layer1_continuous_16rf/20260722_soft_fairness_update4_retry05/SOFT_FAIRNESS_UPDATE4_REPORT.md`.

Update 5 was not attempted.
