# Layer-1 Stage-2 v9 Fast-Track Update 12

## Classification

- Primary: `FAIL_V9_NUMERICAL_OR_PHYSICAL_CANARY`
- Secondary: `HOLD_FOR_V9_NUMERICAL_FIX`
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260728_identity_stage2_medium_pilot_011_020_retry01\update_011\checkpoint_011`
- Update 13 authorized: `False`

## V9 Contract

- Numerical schema: `mode_specific_v9_scaled_identity`
- Basis: `identity_zero_slack_static_block_equilibrated`
- Numerical-contract hash: `a9fd473567bcf160d25179aaf32cf948b5cd0415e3e585949cdba65836f1f6e9`
- Focused pre-canary gate: `52 passed, 0 failed`
- Focused post-stop gate: `76 passed, 0 failed, 0 errors, 0 skipped`
- Full suite, run exactly once: `680 collected, 674 passed, 2 failed, 0 errors, 4 skipped, 3 warnings`
- Targeted verification after fixing both full-suite failures: `12 passed`
- Task elapsed at closeout: `7085 s` of `28800 s`; remaining: `21715 s`

The production path uses the audited D2 column and complete-cone-block row
scaling with one cold Clarabel call. It adds no retry, fallback, SCS call, or
nearest-PSD repair. The physical covariance basis, objective, constraints, and
all independent postchecks remain unchanged.

## Prospective Canary

- Frozen manifest hash: `7bd38ce56d51c459ddffff77eb19800c71456857d910f2656a625bff08aa9feb`
- Planned composition: `16 normal + 4 switching/service + 4 difficult = 24`
- Generated before stop: `16 / 24`
- Independently reconstructed: `16 / 16`
- Exact canonical hash matches: `16 / 16`
- Numerical-contract passes: `16 / 16`
- Physical passes: `13 / 16`
- Actual-HBF authority passes: `13 / 16`

Three single-invocation `optimal_inaccurate` cases failed the unchanged raw
covariance PSD gate:

| Case | Minimum eigenvalue | Acceptance tolerance |
|---|---:|---:|
| `V9_FROZEN_3_I0` | `-6.330239278045629e-10` | `1e-14` |
| `V9_HELDOUT_1000_I1` | `-2.099569590108394e-10` | `1.0025118189888629e-13` |
| `V9_HELDOUT_1003_I0` | `-1.410127497263048e-09` | `3.3012423742660145e-14` |


All three had one Clarabel invocation and zero retry, fallback, and SCS calls.
Gamma, active-rate, and power checks passed before the PSD rejection. The
runner originally continued the remaining normal observations after the first
failure; that diagnostic stop bug is fixed, and no migration or training was
performed.

## Stopped Phases

- Step-47 production equivalence: `NOT_RUN_AFTER_CANARY_FAILURE`
- Fresh-process repeatability: `NOT_RUN_AFTER_CANARY_FAILURE`
- Migrated checkpoint 011-v9: `NOT_CREATED`
- V8 Update-12 retirement: `NOT_EXECUTED_MIGRATION_NOT_CREATED`
- Pretraining baseline: `NOT_RUN_AFTER_CANARY_FAILURE`
- Fresh v9 transitions 44-47: `NOT_COLLECTED`
- Actor optimizer steps: `0`
- Critic optimizer steps: `0`
- Checkpoint 012: `NOT_CREATED`
- Checkpoint 013: `NOT_CREATED`

Checkpoint 011 and the old identity-v8 Update-12 directory remain unchanged.
No old v8 transition was consumed, and no v9 partial training batch exists.

## Evidence Boundary

The prior historical audit remains `80/80` numerically and physically valid,
but its two historical replay gaps remain unresolved. This prospective failure
does not recover or alter that evidence. This fast-track attempt does not
establish convergence or policy superiority.
