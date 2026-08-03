# Layer-1 Stage-2 v13 Clarabel allowlist and Update 14

## Outcome

- Primary classification: `FAIL_UPDATE14_PERSISTENCE`.
- Secondary recommendation: `READY_TO_RUN_UPDATE14` (the current exact stay-only batch cannot satisfy the movement-gradient gate; the transaction contract needs an explicit next-step decision before retry).
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260803_v13_clarabel_allowlist\migration_checkpoint_013_v13`.
- Checkpoint 014 was not created. Update 15 is not authorized.

## Forensic result

Checkpoint-013 frozen state 0 reproduced in three fresh processes. The root event is `cvxpy.error.SolverError` wrapping raw Clarabel status `InsufficientProgress`, classified as `CLARABEL_INTERNAL_NUMERICAL_STATUS`. The finite canonical problem has shape `[16958, 8209]`, `33353` nonzeros, 12 zero-cone rows, 50 nonnegative rows, and 32 PSD cones of size 32. Its reference hash is `7d2f10d962efcece4c480dfb09c42919548997d6b636fa0badc8a5b856efc688`.

Fixed D1 on the same physical/canonical problem passed three times. Reward was `0.243832342478`, sensing utility `0.247535930112`, minimum q_abs `0.240639404485`, and minimum active-user rate margin `3763881.367565` bps. Reward, sensing, and power spreads were `0.0`, `0.0`, and `4.762346073050594e-11` W.

## Controller and checkpoint 013

- Schema: `mode_specific_v13_d2_primary_d1_precandidate_clarabel_allowlist_actual_hbf_authoritative`.
- Contract hash: `c8550df990266ce86669abe319ca327e6e5141d1f2dad147aa19ac9268b31178`.
- Classifier: `approved_pre_candidate_clarabel_numerical_failure_v2`.
- Allowlist hash: `caf59a8305752e5e4dda81d8e51731acce69974011ba18d0536198460a89a713`.
- Exact entries: `clarabel_panic_svd_1_v1` and `clarabel_insufficient_progress_unpack_v1`.
- Negative trigger tests: 16/16 rejected with zero D1 invocation.
- Historical SVD regression: 3/3 complete production-controller passes.
- Checkpoint-013 v13 reevaluation: 12/12 physical cases passed; core-effect-v2 mean/max KL `0.005427826032` / `0.005759034136`, reward delta mean/p10/min `0.005842285887` / `-0.009174352650` / `-0.030221121977`.
- Migrated v13 baseline: 12/12 passed; source checkpoint remained byte-identical.

## Update 14

The four fresh transitions at steps 52-55 passed all physical and on-policy integrity gates. Rewards were `[0.27309717005988504, 0.26610112252237883, 0.2720969158058666, 0.26756053829958426]`. All four exact continuation-RNG actions sampled stay. The transaction was rejected because `['base_optimizer_gate', 'position_trunk_delta_nonzero', 'position_trunk_gradient_nonzero']`; position-trunk gradient and parameter delta were both exactly zero. No action was resampled, replaced, discarded, or consumed, and no checkpoint 014 was created.

## Verification

- Protected sources: 143 files, 511167321 bytes, byte identity `True`.
- Tests: 741 passed, 0 failed, 0 errors, 4 skipped.
- No generic exception fallback, SCS production path, reward-based solver selection, checkpoint 015, or Update 15 was introduced.
- The captured partial frozen-state reward and sensing values were never accepted.
- This numerical allowlist expansion and attempted additional update do not establish convergence or policy superiority.
