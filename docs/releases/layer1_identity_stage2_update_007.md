# Identity-v8 Layer-1 Update 7

Primary classification: **PASS_IDENTITY_UPDATE7**

Publication status: **READY_FOR_AUTOMATIC_PUBLICATION** on
`codex/identity-stage2-update7`. The exact remote tip is verified after
the report commit because a commit cannot contain its own final hash.

## Source And Cached Baseline

- Source commit: `e2f5993d248ec6b00b3f703ab3c43c0723587a9d`
- Explicit source checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260725_identity_stage2_update6_retry04\checkpoint_006`
- Source file hashes: `{"actor": "ad74b4dde935649644f718fc702129584dcb641bec54eb2c307dd338fd9538a7", "critic": "91bbb1e9ae08f32598db58ed492e5028dc2021dbc5d4d6198b357663dcc70a0d", "metadata": "04b9bc55a377414713eafb1df80c1acd639fd657d5e8e0f631707110d78d15eb", "state": "99b65759bb2a36b979b117d72a2336ef13d2fc92571960a74a34b6657c8d5660"}`
- Semantic environment hash: `9387f116c01eab4c0f0122d5061f261e2b57f1c232b1069e8cf80e77e70e24e2`
- Cached Update-6 evidence hash: `fb66bf282a7f183c28730b97fa6b524984a31638decc22fe67560180e53d0628`
- Cached panel order: `[2, 1, 0, 3]`
- Physical pre-panel reruns: **0**

The tracked Update-6 report/JSON blobs, checkpoint bytes, observation hashes,
actions, placements, rewards, utilities, rates, fairness values, identity
hashes, and physical/HBF checks matched. Cached evidence was read-only and was
not used as rollout data.

## Fresh On-Policy Rollout

- Steps: `[24, 25, 26, 27]`
- Transition hashes: `['54fe554c8af9b411eadca3e29b738e95e3509fdd8f5f7499d3d0d79d6b9546fb', 'd77f4aa9f90b4a2bf984c01cd9341173634fae6e45a196b28bffbae7bac0a40f', 'eb6fae4126e4c2b18dc8cce56946992018b3da27fb79a147c1510a93342b95c5', '83c70f41ec48bff7c1c40e764c5b3f72e0a08dcca30413a7cfc66eec21f2d7b1']`
- Sampled / entered / unique: `4 / 4 / 4`
- Reuse / replacement / discard / mixed policy versions: `0 / 0 / 0 / 0`
- Total consumed before update: `24`
- Identity: `identity_zero_slack`, `mode_specific_v8`,
  `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`, gap `v2`

All rollout and post-panel intervals passed PSD, physical-power, gamma,
active-user-rate, factorization, and actual-HBF-authority checks. SVD, retry,
fallback, invalid candidate, accepted-invalid covariance, unknown/fatal
advisory, and invalid-log2 counts were all zero.

Solver-native primal/dual/gap values were not exposed by this CVXPY/CLARABEL
build: rollout `51` calls and
post panel `54` calls are
recorded as `NOT_EXPOSED`; no residual is inferred. The factorized gamma
satisfaction fraction was 1.0. The exact minimum active-user rate margin was
`3772139.8226996865` bps.
Numeric gamma margin was not retained by the established compact interval
schema; its fraction-one gate and all underlying hard postchecks are retained.

## Transactional Update

- Critic then actor steps: `1 / 1`
- Counters: actor `6 -> 7`, critic `6 -> 7`
- Actor / critic loss: `-0.1445883619029645` /
  `0.11253674527141075`
- Actor / critic gradient norm: `2.9915220871036685` /
  `4.212053470019735`
- Actor / critic clipping activated: `False` /
  `False`
- Position-trunk gradient: `0.0008033164717922449`
- Duration-head gradient / absolute delta: `0.0 / 0.0`

Grouped absolute/relative deltas:

| Group | Absolute | Relative |
|---|---:|---:|
| full_actor | 0.012415238906995673 | 0.0005552961087204216 |
| full_critic | 0.23425633754364264 | 0.020466471266007355 |
| position_trunk | 0.0066976916037170915 | 0.00041959696565255987 |
| position_head | 0.0009374121711493438 | 0.00029120927806772006 |
| stay_head | 0.0001478729770701461 | 0.00015292823443898427 |
| duration_head | 0.0 | 0.0 |

Critic calibration pre/post MSE was `0.22507349054282189` /
`0.0501360816297848` (ratio `0.22275427243283474`);
pre/post MAE was `0.4458508452266394` /
`0.17692718989229728`. The fixed maximum allowed ratio was 1.20.

Rollout/frozen mean combined KL was
`0.016597582809854808` /
`0.00727407487284361`. Frozen
maximum per-state KL was
`0.014576640730325037`.
Rollout/frozen mean relative critic drift was
`0.14003585412916847` /
`0.0635265308888483`; frozen maximum was
`0.14787861509557412`. Frozen
deterministic stay flips: `0`.
Every fixed persistence gate passed without retuning.

## Runtime

Reduced-FD-family parent time was
`1134.532907199915` s. The dominant recorded child was
Python/fixed-reference orchestration and allocation at
`1126.892346299821` s;
the existing reduced solver/search itself used
`7.32334200006153` s.
Candidate scoring is `NOT_PRESENT`.

Switching/service parent time was
`170.611027499981` s. Its dominant child was
orchestration/serialization at
`156.01492979995965` s,
followed by existing Stage-2 solve time
`14.578649600007338` s.
Both child ledgers reconcile at accounted fraction 1.0 with zero unattributed
time.

## Checkpoint And Panel

- Checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_update7_retry02\checkpoint_007`
- File hashes: `{"actor": "3dc6a5f729b7aef711c2d366f95558eacbbe0d3446b2489591920ff7f37bc340", "critic": "7f3a4e7c11b5353900adb69e7676221baa4cb8c5e71fb2587e0706ef6ca2f895", "metadata": "a9f75ebe35fe20e216b9873fbbc07d5f6d22240cff4a6db62b01faa4eb83753a", "state": "f2570a43487520908110ce9c1dc10b1dc83cf23af9234ecab3323d86a1628a52"}`
- Counters / rollout / consumed: `7/7`, `0`, `28`
- Fresh-process reload: **passed**

Cached-pre to post rewards:

| State | Cached pre | Post | Change | Valid |
|---:|---:|---:|---:|---|
| 2 | 0.2305836810147415 | 0.2305836810147415 | 0.0 | True |
| 1 | 0.26796199689868977 | 0.26796199689868977 | 0.0 | True |
| 0 | 0.20711662887655125 | 0.26818658215425606 | 0.061069953277704814 | True |
| 3 | 0.2353714345644497 | 0.2353714345644497 | 0.0 | True |

Reward decreases were not a hard gate and no policy-improvement claim is made.
Fairness added no solver call; deficits and penalties remained finite, bounded,
and nonfatal.

## Trend And Tests

The tracked CSV `layer1_identity_stage2_training_trend_004_007.csv` uses only
tracked or cryptographically verified evidence and writes `N/A` for
historically unrecorded fields.

Full suite: `596` collected, `592` passed,
`0` failed, `0` errors,
`4` skipped, `0` xfailed, and
`3` warnings.

## Limits

This is one update only. It does not establish convergence or policy
improvement, does not authorize long training, and does not authorize Update 8.
Update 8 was not attempted.
