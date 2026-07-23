# Layer-1 Soft-Fairness Updates 5-6 Closeout

## Classification

Primary classification: `FAIL_NUMERICAL_OR_SAFETY`.

The guarded continuation started from the independently reloaded checkpoint
004, passed both fixed pre-update matched evaluations, and generated two valid
fresh Update-5 transitions. The third transition stopped on a hard HBF
numerical/physical failure. The incomplete batch was discarded without an
optimizer step. Update 6 and Update 7 were not attempted.

This is a continuation smoke result. It establishes neither convergence nor
policy improvement.

## Source And Contract

- Required source commit:
  `1c7b42301eee905a4be15af5f7615cad0707cdd8`
- Source branch: `codex/soft-fairness-update4`
- Publication branch: `codex/soft-fairness-updates-5-6`
- Run implementation hash:
  `f65f655cc232ced76b5f75b71b748d9e514b099bf8483f1d49273049fe3f497f`
- Update-4 run hash:
  `6345faca3728e0adab2555b6c0355da6003ac1a2f68528f2fd84d0ae17f3081b`
- Reward schema:
  `fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_lambda_0p05_actual_hbf_v3`
- M4 schema/hash: `mode_specific_v7` /
  `61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae`

The implementation-hash difference is expected. Update 4 recorded a dirty
tracked diff and two then-untracked files, while this branch adds the guarded
continuation runner and exact solve-boundary advisory capture. No optimization
problem, fairness solve, solver pass, or solver-iteration increase was added.

The publication commit is reported by `git rev-parse HEAD` and in the task
closeout response. A Git commit cannot contain its own final hash without
changing that hash.

## Checkpoint And Updates

Checkpoint 004 independently reloaded with actor/critic counters `4/4`, finite
parameters and optimizer states, all required RNG states, the environment
snapshot, empty rollout state, total consumed count 16, reward provenance, and
current M4 identity. Its four files retained their pre-run SHA-256 hashes.

| Update | Outcome | Fresh transitions | Actor/critic step | Counter result | Checkpoint |
|---|---|---:|---|---|---|
| 5 | Hard stop at global step 18 | 2 generated, 0 consumed | Not run | `4/4` unchanged | 005 not created |
| 6 | Not attempted | 0 | Not run | `4/4` unchanged | 006 not created |
| 7 | Not attempted | 0 | Not run | `4/4` unchanged | Not authorized |

The generated transition hashes were
`e87dbcb8de07dc7ddd284dc79c2470147e569293b406a18869ac7067de52a495`
and
`e93904dcdbfff0a61cdd0b1d61a16bcdfbb7767d3a40c853ba06eaef8ef2c375`.
Both used checkpoint 004 policy hash
`5041b784e81ccc6392992e4f34295d6529bc07be0254ccc2dea9ea9a8ce9fbee`
and critic hash
`6b7c72cc8ab465109521eb27339a614505337d14aa5e342a322161cb23f60a18`.
They were unique, fresh, and kept separate from prior updates. The failed
transition was not replaced or resampled.

No actor/critic loss, gradient, or parameter delta exists for Update 5 or 6.
In particular, position-trunk gradient and position-trunk parameter delta are
`not computed`, because the hard stop occurred before GAE and optimizer work.

## Hard Failure

At Update 5, transition offset 2, global step 18:

1. Fast interval 0 passed all hard postchecks, factorization, actual-HBF
   authority, power, gamma, and active-user rate checks.
2. Fast interval 1 CLARABEL Stage 2 stopped after 8.640355 seconds with
   `PanicException: SVD error: SVD(1)`.
3. The existing cold SCS fallback ran once, returned `optimal_inaccurate` at
   its unchanged 20,000-iteration budget after 477.813604 seconds, and failed
   independent `psd_within_tolerance` and `physical_power` postchecks.
4. The HBF result was marked failed and the on-policy validator rejected the
   null HBF utility.

The atomic replay package is local at
`runs/layer1_continuous_16rf/20260723_soft_fairness_updates_005_006_retry03/failed_transitions/failure_000`.
Its full package SHA-256 is
`58f4ae2247ff70478eaf104b511820d2724a9f8f70c439220433fad8eed9c0cf`.
No large replay or checkpoint artifact is committed.

## Matched Baseline

Both fixed checkpoint-004 states passed every hard gate:

| State | Reward | Attempts | Phase-I interval invocations | Retry/fallback | Advisories |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.1175618044 | 18 | 2 | 0 | 3 |
| 1 | 0.2616532748 | 12 | 2 | 0 | 2 |

Both had gamma and active-user rate satisfaction fractions of 1.0, valid
factorization, actual-HBF reward authority, and valid raw/actual HBF power.
Post-update matched evaluations were correctly not run because Update 5 did
not complete.

## Fairness Audit

Nine valid fast intervals were available before the stop: four matched
intervals, four intervals from the two complete generated transitions, and the
valid first interval of the failed transition. The invalid final interval had
no authoritative fairness value and is excluded rather than imputed.

- Nonzero-deficit fraction: `0/9 = 0`
- Fairness deficit min/median/mean/max: `0 / 0 / 0 / 0`
- Fairness penalty min/median/mean/max: `0 / 0 / 0 / 0`
- Total reward reduction: `0`
- Maximum-deficit target frequency: empty
- Fairness-only solver calls: `0`
- Fairness changed retry/fallback: `false`
- Penalty correlations: undefined because the penalty has zero variance

The one fallback was caused by the CLARABEL exception, not fairness.

## Solver And Advisory Audit

Through the hard stop, exact solve-boundary capture recorded 73 real solver
attempts:

| Phase | Attempts | Runtime seconds | Advisories |
|---|---:|---:|---:|
| Predecision QoS FD | 12 | 65.570067 | 2 |
| Reduced FD | 10 | 3.541100 | 0 |
| Fixed-reference FD | 10 | 3.787874 | 0 |
| M3 communication repair | 10 | 0.513534 | 0 |
| Phase-I-A | 10 | 76.637101 | 0 |
| Phase-I-B | 10 | 79.141757 | 0 |
| Stage 2 | 11 | 693.156745 | 10 |

All 12 advisories were the known
`cvxpy_solution_may_be_inaccurate` category. Advisory mapping failures,
unseen advisory categories, fatal Python numerical warnings, and invalid-log2
warnings were all zero. The CLARABEL panic is separately classified as a hard
solver exception. There were 10 Phase-I interval invocations (20 Phase-I solve
attempts), one Stage-2 fallback, and no fairness-induced retry or fallback.

## Runtime

- Total wall time through stop: 2592.342993 seconds
- Pre-update matched evaluation: 884.658725 seconds
- Update-5 attempt through stop: 1707.684268 seconds
- Channel generation: 0.926577 seconds
- Layer-2 scheduling: 1.775560 seconds
- Stage-2 solve total: 693.157235 seconds
- Stage-2 fallback: 477.813660 seconds
- HBF factorization: 0.573884 seconds
- Actual-HBF validation/metrics: 0.268419 seconds
- Switching/service phase: 371.257209 seconds
- Reward assembly: 0.004235 seconds

Reduced-FD and Phase-I solver runtimes are in the solver table. Neural forward
was included in collection wall time but was not separately timed in the
failure package. GAE, actor backward/step, critic backward/step, checkpoint
005 save/reload, and post-update matched evaluation all took zero because they
were not entered.

## Trend

| Update | Status | Fresh transitions | Actor loss | Critic loss | Position-trunk grad/delta | Mean reward | Matched mean | Mean fairness penalty | Hard failures | Retry/fallback | Advisories | Wall seconds |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | Completed | 4 | 0.002691 | 0.115919 | missing / missing | missing | missing | missing | 0 | missing | missing | missing |
| 3 | Completed | 4 | 0.085502 | 0.143199 | 0.001211 / 0.010697 | 0.239884 | missing | missing | 0 | missing | missing | missing |
| 4 | Completed | 4 | -0.171046 | 0.125434 | 0.000971 / 0.007817 | 0.231405 | 0.189608 | missing | 0 | 0 | 5 | 3701.922403 |
| 5 | Failed before update | 2 generated / 0 consumed | not run | not run | not computed / not computed | 0.209765 partial-only | 0.189608 pre-update | 0 | 1 | 1 | 7 rollout-prefix | 1707.684268 |
| 6 | Not attempted | 0 | not run | not run | not computed / not computed | missing | not run | missing | 0 | 0 | 0 | 0 |

Missing historical values are not reconstructed speculatively.

## Verification

- Modified-module compilation/import checks: passed
- Focused suite: `221 passed`
- Established legacy HBF/partial-service subset: `62 passed`
- Update-4 companion module rerun: `20 passed`
- Skipped tests: `0`
- Expected failures: `0`
- `git diff --check`: passed; only line-ending conversion notices were shown

The 20-test companion rerun is also contained in the 221-test focused
selection, so these counts are invocation counts rather than a claim of 303
unique tests. Artifact-dependent whole-suite tests were not run and no absent
historical artifact was regenerated. This report does not claim that the full
repository suite passed.
