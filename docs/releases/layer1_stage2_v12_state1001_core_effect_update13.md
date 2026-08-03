# Layer-1 Stage-2 v12 core-effect audit and Update 13

## Outcome

- Primary classification: `FAIL_POST_UPDATE13_CORE_EFFECT_EVALUATION`.
- Secondary recommendation: `HOLD_AT_CHECKPOINT013_FOR_POLICY_EVALUATION`.
- State-1001 primary cause: `CORE_SENSING_DEGRADATION_WITHIN_ACCEPTED_LIMITS`.
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260803_v12_core_effect_continuation\update_013\checkpoint_013`.
- Update 14 remains unauthorized; no checkpoint 014 was created.

## Provenance and reproduction

- Source commit: `9f90bc6fb746a6fdb66810a4e5078d453d202631`.
- Protected set: 185 files, 2292192564 bytes; before/after byte identity `True`.
- Original v1 result remains `FAIL_POST_UPDATE12_EVALUATION`; its SHA-256 remained `390b791401980056e579048fb3a749f78c44b4b98157035a354776d5f281c3cc`.
- All 12 cases for each endpoint reproduced and all physical checks passed.
- State 1001 reproduced in three fresh processes per checkpoint with repeatability hash `9b5bcc9d366936483f5495d1c9c78fe5f3408bfed81a78a47e7d3513b6eed7ca`.

## State 1001

| Metric | Checkpoint 011-v12 | Checkpoint 012 | Delta |
|---|---:|---:|---:|
| Composite reward | 0.235696991088 | 0.160541383311 | -0.075155607777 |
| Signed sensing term | 0.239376312566 | 0.166490513017 | -0.072885799549 |
| Signed queue term | -0.003679245852 | -0.005949044409 | -0.002269798557 |

The exact implemented reward is `sensing_reward_term - rate_violation_penalty - queue_backlog_penalty - slack_penalty - switching_energy_penalty - switching_time_penalty - queue_drop_penalty`. Both endpoint rewards reconstruct within absolute and relative tolerance `1e-10`. The first material divergence is `continuous_target`. Communication, sensing, queue, switching, and numerical hard gates all pass. No explicit absolute per-object sensing floor is configured, so the existing aggregate actual-HBF sensing-quality gate is authoritative and no new floor was invented.

## Prospective v2 authority

- Contract hash: `7c0750c97a6ce64a88a76d61af1583d8206d540ab1909066f435bf5135461784`.
- Evaluation hash: `5263b0f737a2524fab3b3fc32340c04859b0213c4b7854bf153dbd56a2703e87`.
- Mean/max endpoint KL: 0.006061438097 / 0.006502719452.
- Held-out reward delta mean/p10/min: -0.001559435245 / -0.024324943338 / -0.075155607777.
- Warning states: `[1001]`. The minimum-state decline is diagnostic under v2 because that state's core gates pass.

## Update 13

Exactly four new on-policy transitions at global steps 48-51 were collected from checkpoint 012. All used the unchanged source actor and critic, fixed duration 2, actual-HBF reward authority, zero SCS, and only the predeclared D1 exception when eligible. The four transition hashes are:

- `0af724f996c5d956bdf87f68eda1c3144fd163fd07e6488da93cd644a8caccb8`
- `10bad5783ad4923f9b9759a9a0c1426f071a8d9c2fc85c517adadc8e5250666e`
- `5f5f84487ccfb29abfde778529d549951f62582d35e3c6e0378e574f5590401b`
- `f14f535d15ee48317637fa03e8d6d7fc6b3dd712577dbe8cf0bc8a6843f6d9c1`

One critic step and then one actor step completed. Actor loss `-0.11755005918688295`, critic loss `0.040156662630812794`, actor/critic gradient norms `4.30191823014947` / `2.554837515088327`, position-trunk gradient `0.0008129039915890954`, and duration-head gradient `0.0`. Full actor/critic/position-trunk relative deltas were `0.0004311034329217948`, `0.01699789864137248`, and `0.0004436651139257524`. Checkpoint 013 reloaded independently with counters 13/13, 52 consumed transitions, and an empty rollout.

## Checkpoint 013 evaluation

- Frozen/policy/physical panels: 4 / 32 / 8, with 12 total physical cases.
- Mean/max KL: 0.005427826032 / 0.005759034136.
- Reward delta mean/p10/min: 0.017278606095 / -0.008877944890 / -0.029593149633.
- Warning states: `[]`.
- Valid physical cases: 11 / 12.
- Failed physical cases: frozen state 0: RuntimeError (null HBF utility cannot enter on-policy rollout).
- Failed interval evidence: source=NONE, status=failed, fallback_count=0, SCS=0.
- Every v2 hard gate passed: `False`.

## Verification and limits

- Full suite: 718 passed, 0 failed, 0 errors, 4 skipped.
- The reward, actor, critic, optimizer, scheduler, channel model, Stage-2 constraints, PSD realization, and D1 trigger were not changed.
- No old transition or diagnostic bundle entered training; no action was replaced, discarded, or resampled; no reward-based solver selection or SCS production path was added.
- This core-effect policy and one additional four-transition update do not establish convergence or policy superiority.
