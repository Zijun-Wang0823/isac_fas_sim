# Layer-1 Stage-2 v12 D1 SVD fallback and Update 12

## Classification

- Primary: `FAIL_POST_UPDATE12_EVALUATION`
- Secondary: `HOLD_AT_CHECKPOINT012_FOR_POLICY_EVALUATION`
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260802_v12_d1_svd_fallback\update_012\checkpoint_012`
- Update 13 authorized: `false`

## Numerical contract

The v12 controller attempts audited D2 scaled identity once. It invokes the fixed D1 `gram_orthonormal_zero_slack` representation once only after the exact pre-candidate `PanicException: SVD error: SVD(1)` signature with zero candidate, no mapped covariance, and no factorization. There is no D1/D2 reward comparison and actual-HBF metrics remain authoritative.

Schema: `mode_specific_v12_d2_primary_d1_svd_fallback_actual_hbf_authoritative`

Contract hash: `085e6d0263a13a9995790f7b72f94642f051a49ce27ac52c1504827c798de109`

## Validation

- D2 panic reproduced in 2/2 fresh processes before candidate creation.
- Exact failed chain passed in 3/3 fresh fallback processes with zero repeatability span in reward, sensing, and power.
- Negative trigger tests passed; the material gamma-0.8125 control remained rejected with D1 disabled.
- Focused closed-loop canary passed 9/9 chains and 18/18 intervals: 17 D2-only intervals and 1 approved D1 interval.
- Ordinary D2 regression passed 6/6 with zero fallback and zero deterministic reward drift.
- Checkpoint-011-v12 migration and independent reload passed.
- Four fresh Update-12 transitions were collected at global steps 44-47; exactly one critic and one actor step passed; checkpoint 012 independently reloaded.

## Post-update evaluation

All 12 checkpoint-012 physical cases passed. Endpoint policy KL passed (`mean=0.0060614380974`, `max=0.00650271945177`). Mean and linear-p10 held-out reward deltas passed (`-0.00155943524469`, `-0.0243249433383`), but the minimum reward delta was `-0.0751556077772`, below the required `-0.05`. Therefore the primary result is a post-update evaluation failure and Update 13 remains unauthorized.

## Scope

The old v11 interval 0 was not reused, failed interval 1 was not resumed, the failed replay package and diagnostic bundles were not consumed by training, no action was replaced/discarded/resampled, no SCS production path was added, and checkpoint 013 was not created. This numerical fallback and one-update canary do not establish convergence or policy superiority.
