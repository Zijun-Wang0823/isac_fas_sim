# Layer-1 Stage-2 v11 Actual-HBF Authority and Update 12

## Classification

- Primary: `FAIL_UPDATE12_V11_FINAL_EFFECT`
- Recommendation: `HOLD_FOR_V11_NUMERICAL_FIX`
- Numerical schema: `mode_specific_v11_scaled_identity_actual_hbf_authoritative`
- Realization mapping: `actual_hbf_authoritative_psd_projection_v1`
- Contract hash: `824e8742e2f207adbc4c9298684f7fecbe2e6576febafe96fb399941ec4905fb`

## Completed Validation

- Three formerly raw-PSD-rejected cases: 3 / 3 final actual-HBF passes.
- Historical material negative control: rejected by final actual-HBF gates.
- Complete canary: 24 / 24 final-effect passes.
- Independent reconstruction: 24 / 24.
- Fresh-process repeatability: 18 / 18.
- Checkpoint-011-v11 migration and fresh reload: passed.
- Pretraining baseline: 32 policy states, four frozen physical states, and eight held-out physical states passed with the checkpoint unchanged.

## Update-12 Stop

Fresh collection began from migrated checkpoint 011 with its preserved RNG at
global step 44. Interval 0 completed with one cold Clarabel solve and valid
actual HBF. Interval 1 produced a Clarabel `PanicException` before any Stage-2
candidate existed:

- Failure: `PanicException: PanicException: SVD error: SVD(1)`
- Failed physical-state hash: `4fbcd0d109b7946aa40235bf6f90edd1ed298feae8ab8ef3f3f0815871476c20`
- Failed channel hash: `09ec024d5eec91ec5f64580dd963f7ffb074464da517f80bc2c9160b7e4d2d22`
- Failed schedule hash: `c6ae10a78722422a402fbdb9b6135e3d7dba0c7f49b6f975955fb7c5919d4187`
- Failed replay package SHA-256: `e4049e059881a87ec0a6eebeec9f07b58fe092be724b39117ad269dae5e4d371`

The exact physical state and channel existed historically, but v11 interval-0
feedback produced a new second-interval schedule. That new canonical problem
was not one of the protected D2 audit cases. The controller preserved the
failed action and stopped with no replacement, no GAE, no optimizer step, and
no checkpoint 012.

## Verification

- Migrated checkpoint unchanged: `True`.
- Protected sources byte-identical: `True`.
- Final pytest: 694 passed, 0 failed, 0 errors, 4 skipped.
- `git diff --check`: `True`.
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260801_v11_actual_hbf_authority\migration_checkpoint_011_v11`.
- Checkpoint 012 created: `false`.
- Checkpoint 013 created: `false`.
- Update 13 attempted or authorized: `false`.

This numerical realization migration and failed one-update canary do not
establish training convergence or policy superiority.
