# Stage-2 Conditioning Forensics

## Classification

Primary classification: `FAIL_NEAR_INFEASIBLE_OR_GENERAL_CONDITIONING`.

The exact failed Stage-2 input is strongly sensitive to numerically equivalent
coordinates, but the requested evidence for a production repair is absent.
The whitened and orthonormal bases have the same retained subspace, nearly
identical canonical scaling, and the same severe canonical conditioning.
Therefore the orthonormal basis is retained as a hash-active forensic mode,
while the production default remains `gram_whitened_zero_slack`.

This is specifically a general-conditioning result, not a near-infeasibility
result. The Phase-I anchor for F is a strict-enough interior point.

## Scope And Provenance

- Required source branch: `codex/soft-fairness-updates-5-6`
- Required source commit: `4540d52762eeb97e8e03c26530225c2bcbce3f02`
- Working branch: `codex/stage2-conditioning-forensics-repair`
- Production effective HBF algorithm hash:
  `61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae`
- Diagnostic orthonormal-mode HBF algorithm hash:
  `9eaeaad3d0d182f6c5f9f9f5b78cad7facb9dc689cdbe5c60e276f986b5d5318`
- Realized-gap algorithm schema: `mode_specific_v7`
- Failed replay package SHA-256:
  `58f4ae2247ff70478eaf104b511820d2724a9f8f70c439220433fad8eed9c0cf`
- Stable control package SHA-256:
  `d0775d35eb1998f82234f060e23b67b5c05d177357ead4701054ea7eaf23853e`

The replay package lacks a standalone checkpoint field, but it contains the
saved observation, RNG, action, environment snapshot, and two exact fast
records. All recomputed channel and schedule hashes matched. The companion
run metadata identifies checkpoint 004 as the latest valid checkpoint.

No transition was regenerated. The saved fixed analog design, channel, FD
result, schedule, QoS target, gamma target, and sensing reference were reused
directly.

## F, S, And C Identities

All cases have active users `[0, 1, 2, 3, 4, 5]`, 16 RBs, FD reduced
dimension 2 per RB, and Stage-2 positive-Gram-subspace dimension 16 per RB.
Every solver input was finite.

| Case | Source | Physical state | Placement | Channel | Schedule |
| --- | --- | --- | --- | --- | --- |
| F | Failed Update-5 interval 1 | `aee51d53578384c6667283e6760c596735edca5d29bf02b76181dcc4765f7c4d` | `7a4df914a79048c1e37ec111b5a4e3cd2a2df14602fd620676a9c62104f80795` | `273d3c794cc288891cd0c876050dbd795ad66181ecd5e8bcb3a25c8c33d245ec` | `9f3a923d77a96da4c81e385f5b7ae201037682efd608b7dbe310dd8f363fa130` |
| S | Neighbor interval 0 from the same top action | `c6a0634730c7df973c6ea600a14d770494a833bb60a21230c191d23da10b4ed3` | `7a4df914a79048c1e37ec111b5a4e3cd2a2df14602fd620676a9c62104f80795` | `06f5c4d71bb9b25fa42f14a3e19c57b91b7cebe1d11d0a20f83f676a3aae3663` | `62842383a20a42b2db9e76eb7d8047638d79220978974250cc773b559b5e53f6` |
| C | Historical exact stable control | `be8ec4ec64659b61b3f54fee46009f0545e8878ac6cf6c6080d087e16b443341` | `448a771fb61af4a17fb79c226766f3fd10452b0eaadecb8dad59d04a605688d7` | `752e45da0c66716a576d7be2b2fe4d9e7a804c21e69e89049d62e116d7b0c727` | `97cd24d0190cc4eaf9de77d1e3b179c3cd08f3437dcffe2dfcce9b95f2302301` |

F and S also matched:

- state observation:
  `07e000b6672702cf073d2d3852c7c1ead2608d6d64da8dc0b546a369117ac844`
- sampled action:
  `3eedbb55eddcd83a3065f3cdff2849d6fe5e09d72a6f54f5794b8fd77aacee4e`
- policy RNG:
  `f90f85e5e5caa6e806597140593b8730341809e9ded0ea0def107821635cff1c`
- NumPy RNG:
  `e7a446fd4159fea809c8f4b377cec68a6cd1da39041073ebbfe4b55b108a1ce4`
- Python RNG:
  `d40fa455e26272a7735f4f780bfc2f8b5ea86a5dad3507ad256d52d90de61277`

## Coordinate-Invariance Audit

Let `R_BB = B X B^H`. For the whitened basis,
`B = U Lambda^(-1/2)` and `B^H G B = I`. For the orthonormal
basis, `B = U` and `B^H G B = Lambda`.

| File/function | Expression | Representation | Basis invariant | Required metric | Defect |
| --- | --- | --- | --- | --- | --- |
| `hbf_full_covariance._build_gram_whitened_stage2` | `X_C >= 0`, `X_S >= 0` | Reduced `X` | Yes under invertible congruence | None | None |
| same | total physical power | Reduced `X` | Yes | `B^H G B` | None; whitened production keeps exact historical `trace(X)` |
| same | desired communication signal | `B^H h h^H B` | Yes | Transformed channel matrix | None |
| same | inter-user communication interference | `B^H h h^H B` | Yes | Transformed channel matrix | None |
| same | sensing-covariance interference | `B^H h h^H B` | Yes | Transformed channel matrix | None |
| same | hard gamma constraints | Transformed traces | Yes | Transformed channel matrices | None |
| same | sensing illumination and epigraph | `B^H a a^H B` | Yes | Transformed sensing matrices | None |
| same | fixed-reference and relative fairness terms | Transformed sensing traces | Yes | Transformed sensing matrices | None |
| `_rf_covariance_to_reduced` | warm-start coordinate map | Reduced `X` | Yes | Left inverse of `B` | None |
| `_gram_whitened_candidate_audit` | transformed PSD, power, gamma, rate, sensing | Reduced `X` plus metric | Yes | `B^H G B` | None |
| original-coordinate postchecks | PSD, power, gamma, rate, sensing | Reconstructed `B X B^H` | Yes | Physical `G`, channels, sensing matrices | None |
| factorization and actual-HBF evaluation | factorized RF covariance | Reconstructed physical covariance | Yes | Physical analog map | None |

No current expression incorrectly assumes Euclidean orthonormality. In
particular, historical `trace(X)` is correct for the whitened production
basis. The diagnostic orthonormal mode uses
`trace(Lambda X)` exactly.

The A/B variable mapping is:

```text
X_B = Lambda^(-1/2) X_A Lambda^(-1/2)
X_A = Lambda^(1/2) X_B Lambda^(1/2)
```

Focused tests verify both maps preserve the physical covariance, PSD cone,
and physical power to `1e-12`.

## Gram And Transformed-Coefficient Audit

Across all 32 saved F/S Gram matrices:

- retained eigenvalue minimum: at least `0.9999999999999996`
- retained eigenvalue maximum: `1.0`
- positive condition number: at most `1.0000000000000004`
- discarded modes: `0`
- truncation threshold: `1e-10`
- `||U||_2 = 1`
- `||W||_2 <= 1.0000000000000002`
- `||W||_F = 4`
- maximum and median `1/sqrt(lambda) <= 1.0000000000000002`
- whitening residual: approximately `1e-15`
- subspace-projector residual: `0`

The 320 communication and sensing coefficient comparisons have:

- maximum whitened-to-orthonormal norm or dynamic-range ratio:
  `1.000000000000001`
- amplification counts above `1e4`, `1e6`, `1e8`, and `1e10`: all `0`
- finite and Hermitian transformed matrices in both coordinates

Thus small retained Gram modes and coefficient amplification are absent.

## Canonical Problem Audit

CVXPY's official CLARABEL problem-data interface was used before each solve.
No full sparse matrix is tracked.

| F metric | Whitened A | Orthonormal B |
| --- | ---: | ---: |
| Canonical hash | `9cedd2946c129e2dee902f3a6529a0bd5f9ee195a4752ecb397a58dd8597721a` | `ee46c6c004d8bae92be2b0a35da9c6c3652683c38929e5d82215eccf0621a302` |
| Shape | `16958 x 8209` | `16958 x 8209` |
| Nonzeros | `33353` | `33353` |
| Equalities / inequalities | `12 / 50` | `12 / 50` |
| PSD cones | `32 x size 32` | `32 x size 32` |
| Coefficient dynamic range | `1.8641823237e13` | `1.8641823237e13` |
| Row-norm ratio | `1.9724270324e9` | `1.9724270324e9` |
| Column-norm ratio | `1.1223587958e8` | `1.1223587958e8` |
| Largest singular value estimate | `1.7088835073e9` | `1.7088835073e9` |
| Smallest retained singular value | `1.1039459817` | `1.1039459817` |
| Condition estimate | `1.5479774695e9` | `1.5479774695e9` |
| Zero rows / columns | `512 / 0` | `512 / 0` |
| Exact duplicate excess rows | `4352` | `4352` |

S and C also retain identical dimensions between A and B. Their canonical
coefficient dynamic ranges are approximately `2.03e13` and `2.45e13`,
respectively. A and B differ in canonical hashes but not in any material
conditioning summary.

The 512 zero rows are exactly 16 rows in each of the 32 complex-lifted PSD
cones. The 4352 repeated rows likewise arise inside CVXPY's symmetric complex
PSD cone lift. They are not duplicate high-level constraints with
interchangeable cone semantics and cannot be deleted as ordinary redundant
linear inequalities. The counts are identical in passing S/C and in both F
bases, so duplicate-row degeneracy is not isolated as the cause.

## Phase-I Anchor Margins

For F in production coordinates:

- anchor hash:
  `e48eb4a3938717903b49fabb7bcf4d90ebdaec45b7be7b8dd5b30542824bb322`
- classification: `strict_enough_interior_for_numerical_use`
- minimum inequality or PSD margin: `2.810684712993666e-05`
- minimum reduced covariance eigenvalue: `2.810684712993666e-05`
- maximum equality residual: `3.2885003856293615e-15`
- boundaries below `1e-12`, `1e-10`, `1e-8`, and `1e-6`: all `0`
- all variables finite

For S, the corresponding minimum margin is
`2.446130725087111e-05`, the maximum equality residual is
`3.034092345855638e-15`, and all four boundary counts are zero.

C uses the historical sensing objective, for which `phase1a` is not part of
the exact saved path. It carries the accepted
`certified_numerical_zero_slack_from_m3` certificate and passes every
independent Stage-2 and actual-HBF postcheck. No new Phase-I problem was added
to manufacture an anchor for C.

## Controlled Basis Results

| Case / basis | Stage-2 result | Attempts | Utility | q_abs min | Raw power (W) | Stage-2 / total runtime (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| F / whitened A | `SVD(1)` exception | no candidate | unavailable | unavailable | unavailable | `9.513 / 25.135` |
| F / orthonormal B | `optimal_inaccurate`, accepted | 1 | `0.2943259459876014` | `0.26984325380491625` | `0.9999999890685243` | `29.808 / 48.362` |
| S / whitened A | `optimal_inaccurate`, accepted | 1 | `0.29462614320439356` | `0.2740215765725003` | `0.9999999954539116` | `24.524 / 40.308` |
| S / orthonormal B | `optimal_inaccurate`, accepted | 1 | `0.2946261575731476` | `0.27402158993428066` | `0.9999999955845867` | `24.508 / 40.753` |
| C / whitened A | `optimal_inaccurate`, accepted | 1 | `0.26249985906188295` | not in historical schema | `0.9999999971371066` | `21.022 / 33.711` |
| C / orthonormal B | `optimal_inaccurate`, accepted | 1 | `0.2624998784337977` | not in historical schema | `0.9999999972023214` | `21.646 / 34.190` |

For accepted B results:

- factorized gamma fraction: `1.0`
- active-user rate-target fraction: `1.0`
- raw and factorized power checks: pass
- covariance PSD checks: pass
- factorization check: pass
- actual-HBF authority: confirmed
- invalid-log2/domain warnings: `0`

S differences, B minus A:

- utility: `+1.4368754e-08`
- q_abs minimum: `+1.3361780e-08`
- raw power: `+1.306751e-10 W`

C differences, B minus A:

- utility: `+1.9371915e-08`
- raw power: `+6.52148e-11 W`

These are numerical differences. The solver-attempt count remains one.
Full-coordinate `B = I` was unnecessary because A/B already isolated
coordinate sensitivity and the full coordinate problem would not clarify why
their scaling summaries are unchanged.

## Warm Start And Solver Settings

All F whitened setting probes retained canonical hash
`9cedd2946c129e2dee902f3a6529a0bd5f9ee195a4752ecb397a58dd8597721a`.

| Setting | Warm start | Result |
| --- | --- | --- |
| Production, equilibrated QDLDL | Yes | `PanicException: SVD error: SVD(1)` |
| Equilibrated QDLDL | No | `PanicException: SVD error: SVD(1)` |
| Equilibrated FAER, chordal off | No | `PanicException: SVD error: SVD(1)` |
| No equilibration, FAER, chordal off | No | CLARABEL `SolverError` |

Cold start, chordal decomposition, direct linear solver, and equilibration
therefore do not isolate a supported production setting that fixes F.
No iteration limit, time budget, tolerance, retry count, or fallback was
increased.

## Hypothesis Decisions

| Hypothesis | Decision | Evidence |
| --- | --- | --- |
| H1: whitening amplifies small Gram modes | Rejected in the required sense | Gram condition is effectively 1; maximum inverse square root and transformed-coefficient ratio are effectively 1; A and B canonical scaling is unchanged |
| H2: boundary-degenerate Phase-I anchor | Rejected | F minimum margin is `2.81e-05`; no margin is below `1e-6`; cold A still fails |
| H3: duplicate-constraint degeneracy | Rejected as causal | repeated rows are structural PSD-lift rows and occur identically in passing A/B controls |
| H4: one Clarabel chordal or linear setting | Rejected | warm/cold QDLDL and cold FAER with chordal off fail on identical data |
| H5: coordinate-dependent formulation bug | Rejected | complete trace/metric audit and bidirectional covariance mapping pass |
| H6: near infeasibility under hard constraints | Rejected | Phase-I is interior and orthonormal B passes every hard and actual-HBF check |

The demonstrated fact is narrower: a machine-precision coordinate scaling
change alters CLARABEL's outcome for an SDP whose canonical condition estimate
is about `1.55e9` and coefficient dynamic range is about `1.86e13`. Because B
does not materially improve those measures, the evidence does not satisfy
`ROOT_CAUSE_WHITENING_AMPLIFICATION` and cannot authorize the no-whitening
production repair.

## Production Outcome

No primary production repair is selected.

- Production remains `gram_whitened_zero_slack`.
- Its original `trace(X)` power expression and original whitened warm-start
  map are preserved.
- `gram_orthonormal_zero_slack` is available only as an explicit hash-active
  forensic parameterization.
- The orthonormal path carries exact `B^H G B = Lambda` power metrics and
  reconstructs physical covariances before all authoritative postchecks.
- No retry, fallback, solver budget, tolerance, reward, fairness, queue,
  terminal contract, or optimization problem was added or changed.

Changing the production default to the passing B coordinate would be a
plausible experiment, but it is not permitted by this task's minimal-repair
gate because canonical scaling did not substantially improve.

## Validation And Tests

Final combined regression command covered:

- basis equivalence and coordinate invariance
- canonical sparse-data diagnostics
- Gram and duplicate-row diagnostics
- scaled Phase-I, rate-domain, and rate-decomposition cases
- soft-fairness exact replay contracts
- partial-service and survivor dimensions
- HBF authority, full covariance, grouped TTD, architecture search, analog
  refinement, provenance, and historical failed-interval repair

Result: `205 passed, 0 skipped, 0 xfailed, 0 failed`.

Compilation over `channels`, `core`, `diagnostics`, `envs`, `policies`,
`solvers`, `tests`, and `train` passed. `git diff --check` is required again
immediately before publication.

## Local Artifacts

The untracked local evidence directory is:

```text
runs/layer1_continuous_16rf/20260723_stage2_conditioning_forensics_repair
```

It contains:

- `case_identities.json`
- `forensics_summary.json`
- nine per-probe JSON summaries
- `gram_basis_by_rb.csv`
- `transformed_coefficients.csv`

No full canonical sparse matrix, checkpoint, pickle, NPZ, NPY, MAT file, or
solver trace is added to the commit.

## Training Safety

- RL policy updates: `0`
- GAE runs: `0`
- actor optimizer steps: `0`
- critic optimizer steps: `0`
- checkpoint 005 created: `false`

This forensic result does not establish RL convergence, policy improvement,
or superiority over any baseline.
