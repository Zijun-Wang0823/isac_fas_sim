# Identity-v8 Medium Pilot, Updates 11-20

## Result

- Classification: **FAIL_NUMERICAL_OR_SAFETY**
- Accepted updates: `[11]`
- Attempted updates: `[11, 12]`
- Latest valid checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260728_identity_stage2_medium_pilot_011_020_retry01\update_011\checkpoint_011`
- Stop reason: RuntimeError: null HBF utility cannot enter on-policy rollout
- Partial unconsumed batch: `True`.
- Resumable: `False`; resume update is
  `None` and next unattempted update is
  `12`.

## Source And Safety

- Source commit: `4cb621b6e393e714c6ad00dfde8a4fbfbaf8b4c7`
- Source checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_resumed_update_010_retry01\update_010\checkpoint_010`
- Checkpoint 010 unchanged: `True`
- Fresh closeout checkpoint-010 protection:
  `True`.
- Identity: `identity_zero_slack`, `mode_specific_v8`,
  `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`, realized-gap `v2`.
- Update 21 attempted: `False`

## Accepted Update Proof

- Update 11: steps `[40, 41, 42, 43]`, hashes `['dbfbff5cd91de1e05dba41bbaa903cfb7be22d3eb3c86de4cc1458ba9f18d078', 'edac87f0cd3c0faccb8b02bd29fc6e49d94c138dafc2fd739f3ed23720514217', '9afa95d8ec1722f922b8291fa9d4f96ebc37d57f1537b12425905a7facf09b17', '2fbf70964fc9fb0b17404d153f64b34f1424bead927be2f18f28ee9cddc7e33d']`, stay/move `3/1`, on-policy `True`.

- Checkpoint-011 independent reload:
  `True`.
- One actor and one critic step:
  `True` persistence/reload gate,
  actor loss `-0.09104181310536964`, critic loss
  `0.06805494706644406`, entropy
  `0.643638900434827`.
- Actor/critic/position-trunk relative deltas:
  `0.0003951147364858476`,
  `0.018648973605118052`,
  `0.00020697616620083352`.
- Actor/critic/position-trunk gradients:
  `2.9527522085188918`,
  `3.295748858563951`,
  `0.001623605600356074`.
- Duration-head gradient: `0.0`;
  rollout KL `0.009399507675562285`; critic MSE
  pre/post/ratio `0.13610989413288813` /
  `0.020381051855957455` /
  `0.14973967899834548`.
- Mean reward/sensing/rate: `0.2648274064373368` /
  `0.26484581902245885` /
  `71184196.14454883` bps.

## Physical And Protocol

- Accepted Update 11 solver counts: SVD
  `0`, retry
  `0`, fallback
  `0`, invalid candidate
  `0`, accepted-invalid
  covariance `0`.
- Mean fairness deficit/penalty:
  `0.0` /
  `0.0` for rollout intervals;
  all audited rollout/frozen phases
  `1.1307269495415529e-11` /
  `5.653634747707765e-13`.
- Mean/max element displacement:
  `0.0003535790071475399` /
  `0.005617147155667312` m.
- Mean switching time and total switching energy:
  `0.00014042867889168278` s /
  `3.5104759732923444e-05` J.
- Queue mean/max-user bits:
  `10520.930863348429` /
  `24370.869533691213`; arrived/served/dropped:
  `528000.0` /
  `528863.5861261997` /
  `0.0` bits.

## Update 12 Stop

- Three complete packages are preserved unconsumed; no GAE, optimizer
  transaction, checkpoint 012, discard, resample, or replacement occurred.
- Step `44`: `066c8c2dd5b0c7a92ef7a1d8908002510ed29e03be97dd8cab224494948c8590`, package SHA-256 `6c6e70e4ad4fa655d109277c47578eace35b3941f1fadda3fdea7fafd6509a99`.
- Step `45`: `92c1c4d1726ae45c9c82769ce1453f15608fa425f137dc0bff2c561d59089175`, package SHA-256 `715035350151ab27345802e25f634755ec130368c0d8794df2b1009ae31d37f4`.
- Step `46`: `3f1de62efd851e85dfec03edce6dc79eeefa54b5d6dfb5ea351282d3bd77ea26`, package SHA-256 `74abc0855cec4132ec3d58f8984c955e110c7365365920b1df45ca8f0f73992d`.
- Failed sampled action: transition index
  `3`, global step
  `47`.
- Primary solver evidence: `PanicException: SVD error: SVD(1)`.
- The unchanged built-in fallback was entered after the exception and was
  rejected as `fallback_candidate_material_psd_failure` with minimum eigenvalue
  `-1.317001909393735e-06`. Counts are SVD
  `1`, retry `0`,
  fallback `1`, invalid candidate
  `1`, accepted-invalid covariance
  `0`.
- The resulting null HBF utility tripped the hard gate. The pilot did not
  continue.

## Evaluation

- Scheduled evaluations reached: `[]`.
  Checkpoints 012/014/016/018/020 were not reached, so no scheduled physical
  held-out mean, worst-state, lower-tail, or pilot-level gate result exists.
- A read-only closeout policy/projection audit at checkpoint 011 measured
  checkpoint-010-to-011 endpoint mean/max KL
  `0.002752979387529212` / `0.0029725322850078055`
  over the exact fixed 32-state panel. This is not a scheduled checkpoint-012
  gate and is not an accumulated adjacent KL.

### Frozen Panel

- State `2`: reward `0.230583681015`, sensing `0.240165805042`, rate `51842298.8181` bps, valid `True`.
- State `1`: reward `0.267961996899`, sensing `0.277186640361`, rate `68091415.3762` bps, valid `True`.
- State `0`: reward `0.229866000807`, sensing `0.238532467257`, rate `98979293.7273` bps, valid `True`.
- State `3`: reward `0.235371434564`, sensing `0.242655161924`, rate `48114158.7997` bps, valid `True`.

- State 0 reward/sensing/rate:
  `0.2298660008067393` / `0.23853246725696858` /
  `98979293.7273224` bps.
- State 0 checkpoint-010 deltas for reward/sensing/rate:
  `0.03794867859332743` /
  `0.037877952295418627` /
  `-18075472.255130574` bps.
- State 0 stay probability/bit:
  `0.46195834118485885` / `False`; action and
  placement hashes `39fb0f3e320562ca3c1eb5349d0f85c3260130945894931ad9e07df57b38b097` /
  `caeed116c8f125e4cdd7101fec9cc97e8352e36803427068c0437ed3c51bf2aa`.
- State 0 raw target L2/max-absolute drift from checkpoint 010:
  `0.00016903953781412858` /
  `1.3620492051562224e-05` normalized;
  placement hash changed
  `True`.

## Schedule And Runtime

- Four fresh on-policy transitions per accepted update.
- One critic step followed by one actor step per accepted update.
- Endpoint KL is checkpoint-010-to-current over the fixed 32-state panel;
  adjacent KL values are not accumulated for the gate.
- Wall usage: `4925.892` seconds.
- Remaining budget: `38274.108` seconds.
- Update 11 rollout/post-evaluation/transaction/reload time:
  `1426.901168900018` /
  `1416.060552699957` /
  `2.246426999976393` /
  `0.19486960000358522` seconds.
- Stop was numerical/safety-driven, not budget-driven.

## Tests

- Focused cadence:
  `{"all_passed": true, "collected": 20, "errors": 0, "failed": 0, "passed": 20, "runs": 1, "skipped": 0}`.
- Closeout focused validation:
  `{"collected": 43, "command": ".venv\\Scripts\\python.exe -m pytest -q tests\\test_identity_stage2_medium_pilot_011_020.py tests\\test_identity_stage2_resume_update10.py tests\\test_identity_stage2_minipilot_008_010.py tests\\test_policy_projection_diagnostic_007_010.py", "errors": 0, "failed": 0, "passed": 43, "skipped": 0, "warnings": 0, "xfailed": 0}`.
- Full suite:
  `637` collected, `633` passed,
  `0` failed, `0` errors,
  `4` skipped, `0` xfailed,
  `3` warnings.
- `git diff --check`:
  `True`.

## Limitations

This controlled medium pilot does not establish convergence or policy
superiority. The scheduled eight-state physical endpoint evaluation was not
reached, and the preserved failed-action artifact is diagnostic evidence, not
an accepted transition. Source optimizer identity is bound through the exact
checkpoint files and expected-identity audit; the replay packages do not
duplicate semantic optimizer hashes as standalone fields.
