# Layer-1 Stage-2 Step-47 SVD Forensic

Primary classification: `REPRODUCIBLE_CLARABEL_COORDINATE_FAILURE`.

Secondary recommendation: `READY_FOR_STATIC_NUMERICAL_FIX_AUDIT`.

Update-12 decision: `REQUIRES_FULL_UPDATE12_RECOLLECTION_AFTER_VERSION_MIGRATION`.

This is a deterministic, read-only numerical forensic. It does not resume training and does not establish convergence or policy superiority.

## Provenance

- Forensic source commit: `8fdfd17b52674eaab3d4f5751627a57a537fbba6`.
- Source branch: `codex/identity-stage2-medium-pilot-011-020`.
- Forensic branch: `codex/stage2-step47-svd-forensic`.
- Checkpoint: `runs/layer1_continuous_16rf/20260728_identity_stage2_medium_pilot_011_020_retry01/update_011/checkpoint_011`.
- Checkpoint 011 counters are actor 11 / critic 11, rollout size 0, and consumed count 44.
- Checkpoint before/after identity: `True`.
- Update-12 artifact before/after identity: `True`.

## Steps 44-46

All three atomic packages pass the existing provenance audit. Their global steps are exactly 44, 45, and 46; they are complete, unique, unconsumed, duration-2, identity-v8 transitions with all hard gates passed and an exact continuation chain. No GAE or optimizer metadata is attached.

## Step 47 Reconstruction

- Observation hash: `d3d580aec7b50400397eabb6ec3d31ee5db477fa1cd80f43834160c85a9e655f`.
- Masked log-probability: `-0.5188198521726205`.
- Masked entropy: `0.5014354605343707`.
- Stay action / probability: `false` / `0.4762958609560469`.
- Duration and duration index: `2` and `0`; the duration head remains masked.
- The restored latent maps exactly to the persisted target and final placement. No action was sampled or replaced.

## Canonical Determinism

P1, P2, and P3 rebuild identical semantic A/b/c data: `True`.

- A semantic hash: `846a874313caa934000bdf89585da6424a3e00aac9a7190fcbed9616b022016d`.
- b hash: `0c97cf88648cd447760ac10c08551c21a8e6c598f9b392920385e16d4d5be5d8`.
- c hash: `521ca63c1cefc0848366e24298dec62314a7bba807c900a31a12348e1e86d214`.
- Shape / nnz: `[16958, 8209]` / `33353`.
- PSD cones: 32 blocks of size 32.

## Production Reproduction

- P1 warm: `failed`, SVD(1) `True`.
- P2 cold: `failed`, SVD(1) `True`.
- P3 direct canonical: `failed`, SVD(1) `True`.

Reproducibility is `DETERMINISTIC`; it is neither warm-start-sensitive nor CVXPY process-cache-sensitive.

## Scaling And Conditioning

- Coefficient dynamic range: `4.48018762753e+13`.
- Row 2-norm dynamic range: `2014986286.64`.
- Column 2-norm dynamic range: `113345379.757`.
- Sparse-SVD condition estimate: `1547356634.5`.
- LSMR condition estimate: `801.250458415`.
- Zero rows / columns: `512` / `0`.
- Exact duplicate excess rows / columns: `4352` / `0`.

The zero and repeated rows are structural rows inside CVXPY's complex PSD lift; successful historical F/S/C cases have the same counts. The failed instance is nevertheless more extremely scaled than the rich historical comparison corpus.

## Diagnostic Arms

| Arm | Result | Hard-valid | Key evidence |
| --- | --- | ---: | --- |
| D1 | `optimal_inaccurate` | `True` | orthonormal basis, objective `0.2981017507756231` |
| D2 | `optimal_inaccurate` | `True` | fixed diagonal scaling, objective `0.2934532907276584` |
| D3 | `TIMEOUT_GT_900S` | false | fixed SCS arm timed out after >900 s; no candidate |
| D4 | `optimal_inaccurate` | false | exact fallback reproduced material PSD failure |

D1 and D2 are diagnostic evidence only. Neither is installed as a production retry or fallback.

## Fallback PSD

The true global owned-block minimum is `-0.0007771954305350767` in dedicated sensing RB `8`. The previously published `-1.317001909393735e-06` value is the first violating block in iteration order (communication user 3, RB 2), not the global minimum.

- Negative owned blocks: `15`.
- Total negative spectral mass: `0.0015767992168611697`.
- PSD classification: `MATERIAL_PSD_VIOLATION`.

## Nearest-PSD Diagnostic

- Frobenius correction: `0.0009352966307835377` absolute, `0.002239068733162388` relative.
- Trace / power change: `0.0015767992168616016` / `0.0015767992168616018` W.
- Gamma fraction after projection and factorization: `0.8125`.
- Actual-HBF hard-valid: `False`.

Projection repairs PSD but leaves gamma and actual-HBF gates failed. It is not accepted and cannot enter training.

## Feasibility

Classification: `NEAR_BOUNDARY_BUT_FEASIBLE`.

Phase-I has zero sensing slack and roughly machine-scale diagnostic slacks. D1 and D2 are independently hard-valid, while their power and some gamma constraints sit close to active boundaries. This rejects material near-infeasibility as the primary cause.

## Physical Equivalence

D1 and D2 are both valid but physically equivalent within fixed repository tolerances: `False`.
Their covariance relative difference is `0.855835450480776` and sensing-objective absolute difference is `0.004648459651159509`.

## Historical Coverage

Rich F/S/C coefficient-range percentile for step 47: `100.0`.

Updates 5-11 and steps 44-46 contribute their persisted pre-solve hash/dimension/cone metadata only. Missing norm and condition metrics remain explicitly unavailable; no historical optimization was rerun.

## Tests

collected 654, passed 650, failed 0, errors 0, skipped 4, xfailed 0, warnings 3.

## Decision

`REPRODUCIBLE_CLARABEL_COORDINATE_FAILURE` supports `READY_FOR_STATIC_NUMERICAL_FIX_AUDIT`. Because the valid arms select materially different physical covariance points, old identity results and a future migrated implementation should not be mixed. Therefore the original partial batch is `REQUIRES_FULL_UPDATE12_RECOLLECTION_AFTER_VERSION_MIGRATION`.

## Restrictions Confirmed

- Update 12 was not resumed.
- No action was replaced or resampled.
- No new transition was collected or consumed.
- No GAE or returns were computed.
- No actor or critic optimizer step was executed.
- No checkpoint 012 or Update 13 was created.
- Checkpoint 011 and steps 44-46 remained unchanged.
- No diagnostic solution entered training data.

## Limitations

- Clarabel and SCS do not expose complete native residual/gap data through every CVXPY failure path.
- Python peak memory excludes some native solver allocations.
- D3 produced no candidate before its fixed timeout.
- This task diagnoses one exact failed action and does not establish training convergence or policy superiority.

Recorded forensic runtime: `2386.658558599925` seconds.
