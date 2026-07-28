# Layer-1 Policy/Projection Diagnostic, Checkpoints 007-010

## Decision

- Primary classification: **READY_FOR_MEDIUM_PILOT**
- Secondary recommendation: **authorize a fixed-budget medium pilot**
- Source: `ce8b46a3d5ebfa9bca984d4c3b8646ba3633b7f6` on `codex/identity-stage2-resume-update10`
- Diagnostic branch: `codex/policy-projection-diagnostic-007-010`
- Cumulative measured runtime lower bound: `9069.412` seconds
- Final invocation runtime: `2060.834` seconds
- Runtime accounting: runtime_seconds is a cumulative measured lower bound: the maximum of final-invocation wall time and persisted per-row physical-evaluation wall time. It excludes nonphysical overhead from interrupted prior invocations.

This was a read-only diagnostic. It did not run Update 11, GAE, an actor
optimizer step, a critic optimizer step, or create checkpoint 011.

## Checkpoint Provenance

- Checkpoint 007: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_update7_retry02\checkpoint_007`; hashes `{'actor': '3dc6a5f729b7aef711c2d366f95558eacbbe0d3446b2489591920ff7f37bc340', 'critic': '7f3a4e7c11b5353900adb69e7676221baa4cb8c5e71fb2587e0706ef6ca2f895', 'metadata': 'a9f75ebe35fe20e216b9873fbbc07d5f6d22240cff4a6db62b01faa4eb83753a', 'state': 'f2570a43487520908110ce9c1dc10b1dc83cf23af9234ecab3323d86a1628a52'}`.
- Checkpoint 008: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_minipilot_008_010_retry02\update_008\checkpoint_008`; hashes `{'actor': 'e28e522535022b168d409b2bfba44626cffda7b869e49524d2cd17be02a84745', 'critic': '3b5ca420a2209878453d7b0079ea31a9cedda16116ca59bdba1c51caf47be30c', 'metadata': '504986ea7834fc1a712870c1ab3529a0846d0dc4a93d77eb5370b1e52d546122', 'state': '89a98b0a885a7fd87b81c85660d5e4b66b53334117b69306ebd3edb1336c995c'}`.
- Checkpoint 009: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_minipilot_008_010_retry02\update_009\checkpoint_009`; hashes `{'actor': 'f3644b89656cc403ff5a4f935f124fdd2d70e9a217173930b898a14394e1132e', 'critic': '9afa055584c419d635458169bd3a3e8309d93b6e042ef5af2d551aeae0edda9a', 'metadata': '09fbd08da1902549dae2ced238ccf2d4b68d06e07fc4a0764491413caa22579c', 'state': '8bf5b1b56e4d82d7f4a86f6a48c439eaf4b32d54770eff15d77b73b524fb41ef'}`.
- Checkpoint 010: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_resumed_update_010_retry01\update_010\checkpoint_010`; hashes `{'actor': '16bbb590ea0580d4fe52d974e83dd59c9148129c11734f927685777dbd832956', 'critic': '4e66beef0233fb51805c73d9de01e832418f5749c0b55bee54dc7618d4435199', 'metadata': '28ac8abf74f9f97ae53a239164bb6512a85101dbb514f16d4e0e44e6e9c84677', 'state': '44d9a92bdbad6cc8b07cb3ccb55bafd14d5075b05940cfb0ae56cdcdf6b45167'}`.

- Before/after byte identity: `True`.
- Counters: 007 `7/7/28`, 008 `8/8/32`, 009 `9/9/36`, 010 `10/10/40`;
  all rollout buffers were empty.
- Production basis/schema/hash: `identity_zero_slack` / `mode_specific_v8` /
  `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`.

## Exact State 0

- State ID: `0`.
- Observation hash: `83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621`.
- Exact equality across all four tracked evaluations:
  `True`.
- Actor input shape, FA embeddings, current placement, physical-state hashes,
  queue-state hashes, scheduler context, and normalization metadata are in the
  JSON summary.

## Actor And Projection

- 007: stay `0.436685833`, raw-mean L2 `0.127054069`, clips `128`, sorting reorders `295`, reward `0.268186582`, sensing `0.277476436`.
- 008: stay `0.442478793`, raw-mean L2 `0.1419902`, clips `128`, sorting reorders `256`, reward `0.239833266`, sensing `0.249229468`.
- 009: stay `0.447703457`, raw-mean L2 `0.153458816`, clips `128`, sorting reorders `311`, reward `0.214331827`, sensing `0.222767063`.
- 010: stay `0.458183768`, raw-mean L2 `0.160810694`, clips `128`, sorting reorders `384`, reward `0.191917322`, sensing `0.200654515`.

- Controlled coordinates: `512`; full coordinate and per-FA tables are in
  `layer1_state0_port_drift_007_010.csv`.
- Projection neighborhood: **boundary-sensitive**.
- Maximum finite-difference amplification:
  `0.741662642`.
- Projection correctness defect:
  `False`.
- The policy density is evaluated on the persisted raw latent; no projected
  action-density claim is made. Audit status:
  `CONSISTENT_LATENT_ACTION_AUGMENTATION`.

## Physical Decomposition

- Nominal checkpoint-010 reproduction:
  `{'communication_absolute_error_bps': 0.0, 'passed': True, 'placement_hash_match': True, 'reward_absolute_error': 0.0, 'sensing_absolute_error': 0.0}`.
- Local physical candidates: `5`
  (hard cap `8`).
- Tracked state-0 reward components and adjacent deltas are in
  `state0_physical`; unavailable per-user tracked queue arrays are explicitly
  marked rather than fabricated.

## Gradient Attribution

- Status: `EXACT_RECONSTRUCTION`.
- Transitions reconstructed: `12`.
- Same-direction state-0 raw-mean pushes:
  `7`.
- Per-transition gradients use exactly `-A_hat * grad(log pi)`, exclude the
  separate entropy gradient, call no optimizer, and are reported in
  `layer1_gradient_attribution_updates_008_010.csv`.

## Held-Out Evaluation

- Policy/projection states: `32`;
  rows `128`; physical calls `0`.
- Endpoint physical pairs: `8`.
- Reward paired summary: `{"best_improvement": 0.006910381434473201, "degraded": 2, "improved": 1, "maximum": 0.006910381434473201, "mean": -0.0038216681351339633, "median": 0.0, "minimum": -0.03023250418725712, "p10": -0.014145606885978585, "unchanged": 5, "worst_degradation": -0.03023250418725712}`.
- Sensing paired summary: `{"best_improvement": 0.0070827657482122885, "degraded": 2, "improved": 1, "maximum": 0.0070827657482122885, "mean": -0.0037067862410298906, "median": 0.0, "minimum": -0.029129646907657125, "p10": -0.014064080210453137, "unchanged": 5, "worst_degradation": -0.029129646907657125}`.
- No statistical significance is claimed from eight pairs.

## Queue Significance

- Final queue: `[0.0, 8747.370248630472, 0.0, 0.0, 0.0, 0.0]` bits.
- Maximum capacity ratio:
  `0.000874737025`.
- Queue reward penalty: `1.45789504e-05`.
- Practical classification:
  **NEGLIGIBLE**.

## Tests And Limits

- Tests: `{"collected": 625, "errors": 0, "failed": 0, "focused_subset": {"collected": 46, "errors": 0, "failed": 0, "passed": 46, "skipped": 0, "xfailed": 0}, "passed": 621, "skip_details": ["untracked rate-calibration audit artifact unavailable", "untracked final Tier-1 audit artifact unavailable", "untracked Tier-1 case manifest unavailable", "untracked historical pilot launcher unavailable"], "skipped": 4, "status": "PASS", "update_11_test_executed": false, "warning_details": ["CVXPY solution may be inaccurate in the explicit zero-power infeasibility test", "CVXPY nested-list Constant warning in the HBF provenance-path test", "intentional synthetic invalid-log2 RuntimeWarning in the warning-capture test"], "warnings": 3, "xfailed": 0}`.
- This diagnostic does not establish convergence or policy superiority.
- The eight-state endpoint panel is paired evidence, not a significance test.
- State-0 degradation alone was not used for the classification.
