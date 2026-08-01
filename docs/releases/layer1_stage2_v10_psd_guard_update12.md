# Layer-1 Stage-2 v10 PSD Guard and Update 12 Closeout

**Primary:** `FAIL_V10_PSD_SANITATION_MATERIAL`
**Recommendation:** `HOLD_FOR_PSD_CONTRACT_REVISION`

## Decision

The mandatory three-case gate failed the fixed candidate contract. No v10 production schema was installed, no covariance was sanitized, and no later phase was run.

## Three-case forensic

| Case | Owned | Eligible | Minimum eigenvalue | Max normalized negative | Max tau/cap |
|---|---:|---:|---:|---:|---:|
| `V9_FROZEN_3_I0` | 32 | 21 | -6.33023927805e-10 | 0.0319168621933 | 8.1560897326 |
| `V9_HELDOUT_1000_I1` | 32 | 22 | -2.09956959011e-10 | 2.09430906483e-09 | 2.21988702417 |
| `V9_HELDOUT_1003_I0` | 32 | 20 | -1.41012749726e-09 | 4.27150550428e-08 | 4.95529877274 |

The frozen state-3 interval-0 communication block at user 5/RB 5 has a normalized negative eigenvalue of about 0.0319, which is material under the predeclared `1e-7` limit. The held-out failures also exceed the fixed `tau_uncapped <= tau_cap` condition.

## Stop boundary

- Phase F material-fallback test: `NOT_RUN_AFTER_PHASE_D_FAILURE`; the protected historical fallback remains rejected and unconsumed.
- Existing bundles: 16/16 hashes exact and independently reconstructable; the remaining eight were not generated.
- Complete v10 canary, Step 47 equivalence, repeatability, migration, baseline, Update 12, checkpoint 012, and evaluation: not run.
- Latest valid checkpoint remains checkpoint 011 with counters 11/11 and consumed count 44.
- Update 13 is unauthorized and was not attempted.

## Safety and provenance

Protected source files are byte-identical. Production solver and learner code were not changed. No retry, fallback, or SCS production path was added, and no old transition or diagnostic bundle entered training.

This forensic closeout does not establish convergence or policy superiority.
