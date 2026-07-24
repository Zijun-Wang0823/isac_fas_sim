# Stage-2 production-basis stability and static switch

## Decision

Primary classification: **PASS_SWITCH_TO_IDENTITY**

The production Stage-2 basis changes statically from
`gram_whitened_zero_slack` to `identity_zero_slack`. Identity is applicable:
all 16 RF covariance modes are retained on every corpus RB, the optimization
dimension stays unchanged, and no physical projection is lost. The production
path does not try another basis dynamically.

Source commit: `523dc841e5fbc2945bc9e0d9889ff58890a3b487`

| Identity | Before | After |
|---|---|---|
| Stage-2 basis | `gram_whitened_zero_slack` | `identity_zero_slack` |
| M4 schema | `mode_specific_v7` | `mode_specific_v8` |
| M4 hash | `61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae` | `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0` |

The physical configuration hash remains
`0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d`;
M3 remains
`c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3`;
and frozen A2 remains
`50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9`.

## Mathematical audit

Every Stage-2 PSD variable is pulled back as `B X B^H`. Power uses the exact
metric `B^H G B`: identity uses `G`, orthonormal uses `Lambda`, and whitened
uses `I`. Desired communication power, inter-user interference, dedicated
sensing interference, sensing illumination, the epigraph, reconstruction,
factorization, and authoritative actual-HBF checks all use the reconstructed
physical covariance or the exact pullback. No unjustified `trace(X)`,
`norm(X)`, `diag(X)`, or elementwise bound on `X` was found.

Eigenvector modes apply deterministic phase normalization using the first
largest-magnitude pivot. Identity has no eigenvector-coordinate dependence.
Across three fresh processes, every case/mode had deterministic
classification, basis hash, canonical hash, and physical result within the
declared tolerances.

## Corpus

The target was at least 20 unique cases. Only **16**
complete, unique saved inputs were available, so all were used and none were
fabricated. Two duplicate saved records were rejected. Coverage includes F,
S, C, the second exact historical solver input, validated Updates 1-4,
soft-fairness Update 4, and the complete historical failure package.

Every case was run under A, B, and D three times in a fresh Python process:
**144 isolated probes**.

## Stability and runtime

| Basis | Valid | CLARABEL SVD | Fallback | HBF authority | Deterministic | Expected seconds / valid |
|---|---:|---:|---:|---:|---:|---:|
| A whitened | 45/48 | 3/48 | 3/48 | 0.9375 | 1.0000 | 66.967 |
| B orthonormal | 48/48 | 0/48 | 0/48 | 1.0000 | 1.0000 | 33.532 |
| D identity | 48/48 | 0/48 | 0/48 | 1.0000 | 1.0000 | 33.487 |

A reproduces F's CLARABEL `SVD(1)` in all three processes, invokes the existing
SCS fallback, and rejects its invalid PSD/power candidate. B and D solve F,
S, C, and every historical case in one valid candidate attempt with no
fallback and no invalid covariance accepted.

## Physical equivalence

The primary covariance comparison is the transmitted total covariance
`R_x = sum_k C_k + S`. Owner-specific decompositions and surplus user rates are
also reported, but are diagnostic because the feasible sensing-first optimum
is not unique. Hard PSD, total power, gamma, active-user rate, factorization,
finite-value, and actual-HBF-authority gates must pass independently.

| Maximum versus A | B orthonormal | D identity |
|---|---:|---:|
| Normalized total-covariance difference | 0.000286525174 | 0.000166121396 |
| Owner-covariance difference, diagnostic | 0.255956965 | 0.0864918361 |
| Total-power absolute difference, W | 3.88120536e-09 | 2.38117037e-09 |
| Sensing-utility absolute difference | 1.38235595e-06 | 7.96659383e-07 |
| Reward absolute difference | 7.02066544e-07 | 4.21288359e-07 |

B fails the explicit `1e-6` utility ceiling on H01 with
`1.38235595e-06`. D's
maximum utility difference is
`7.96659383e-07` and its
maximum reward difference is
`4.21288359e-07`; all D physical
contract checks pass. D also has the lower maximum total-covariance difference
and avoids eigensolver-dependent coordinates, so it is preferred.

## Post-switch validation

The new production default was replayed on all 16 corpus cases and on three
fresh-process repetitions of F/S/C: **22 post-switch
probes**, all passing. Each basis, canonical, and physical covariance factor
hash matches the corresponding gated D replay.

Checkpoint 004 migrated from `61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae` / v7 to `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0` / v8.
The metadata-only migration preserved actor, critic, both optimizer states,
RNG states, counters, rollout state, and scheduler calibration. Actor/critic
optimizer counters remained `4/4`.
Both existing deterministic matched states
passed without training, and learner hashes were unchanged. The ignored
checkpoint-005 artifact already present in the workspace was fingerprinted
before and after and remained byte-identical; this audit created no
checkpoint 005.

## Tests

Compilation/import checks passed. Pytest collected **545**
tests: **541 passed, 0 failed,
4 skipped, and 0 expected-failed**.
The four skips require absent, untracked historical run artifacts:

- the rate-calibration audit CSV;
- the final Tier-1 comparison JSON;
- the Tier-1 case-selection manifest;
- the historical detached pilot launcher.

`git diff --check` passed. The replay gates additionally cover coordinate
mapping, deterministic phase normalization, identity applicability, official
CVXPY canonical hashes, PSD/power/gamma/rate checks, factorization, warnings,
soft fairness, checkpoint migration, and actual-HBF reward authority.

## Limitations

- No RL update, GAE computation, actor step, or critic step was run.
- No Update 5 or later update was run.
- No checkpoint 005 was created or modified by this audit.
- This is a finite replay corpus and does not prove universal solver stability.
- The audit establishes neither convergence nor policy improvement.
