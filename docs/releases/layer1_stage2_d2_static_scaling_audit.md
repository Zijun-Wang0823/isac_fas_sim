# Layer-1 Stage-2 D2 Static Scaling Audit

## Decision

- Primary classification: `INSUFFICIENT_D2_REPLAY_COVERAGE`
- Secondary recommendation: `INSUFFICIENT_EVIDENCE_FOR_MIGRATION`
- Update-12 decision: `NOT_READY_FOR_UPDATE12_RECOLLECTION`
- Candidate eligible for migration: `False`

## Provenance And Protection

- Source branch: `codex/stage2-step47-svd-forensic`
- Source commit: `27cd96c5aff10bf86aa2dfe4599ec4790cd0d009`
- Checkpoint: `C:/Users/11855/OFDM(2)/OFDM/CrosslayerRL/isac_fas_sim/runs/layer1_continuous_16rf/20260728_identity_stage2_medium_pilot_011_020_retry01/update_011/checkpoint_011`
- Checkpoint 011 unchanged: `True`
- Entire pre-existing Update-12 directory unchanged: `True`
- Six forensic source artifacts unchanged: `True`

## Corpus

- Discovered replay candidates: 82
- Manifest-declared replayable candidates: 82
- Exactly reconstructed replayable cases: 80
- Completed primary D2 cases: 82
- Primary D2 target solves: 80
- Canonical replay failures before target solve: 2
- Metadata-only/excluded cases: 24
- Exact duplicates removed: 0
- Frozen manifest hash: `a1fcfdc147f4c9ab6199c4d426472ca1021414a12f6bc403c479ab7074de91f5`

The 24 exclusions are the eight latest frozen-panel Stage-2 intervals and the
16 fixed held-out-panel Stage-2 intervals. Aggregate evaluation metrics exist,
but the channel, schedule, reduced-FD, fixed-reference, and direct Stage-2
objects needed for exact reconstruction were not persisted. The manifest lists
the artifact-level reason for every excluded case.

## Algebra And Static Contract

- Bidirectional `x = D z` and `s_scaled = E s` mapping: `True`
- Objective and primal-equation residual tolerance: `1e-10` absolute/relative
- Positive invertible D and E: `True`
- Uniform positive scaling within every complete cone/equality block: `True`
- Two fresh-process scaling constructions equal for every replayable case: `True`
- Result/action-dependent inputs in the scaling function: `none`

Across 80 constructed D2 cases, column scales span
`5.7417803346634735e-05` to
`0.8408964152537146` and block-row scales span
`0.004424381456631342` to
`93.23670207821247`. All four aggregate clip counts are
zero. The per-case scale and cone-block tables are published in the
scaling-statistics CSV.

## D2 Results

- Numerical coverage passes for all reached/solved cases: `True`
- Physical hard gates pass for all reached/solved cases: `True`
- Canonical replay failure IDs: `U06_G020_T00_I1, U09_G032_T00_I1`
- Identity-success objective quality gates pass: `True`
- Failed case IDs: `U06_G020_T00_I1, U09_G032_T00_I1`
- Step-47 reproduction passes: `True`
- Step-47 objective: `0.2934532907276584`
- Step-47 sensing utility: `0.29345329229794753`
- Step-47 total power: `0.9999999982687833` W
- Step-47 iterations: `148` (diagnostic only)

Every primary solve uses one D2 Clarabel target invocation, no retry, no SCS,
no D1/identity result selection, and no fallback. Earlier identity calls in a
transition replay are reconstruction-only prefixes needed to recover the exact
stored later-interval scheduler state; they are not retries of the target.

## Baselines And Repeatability

- Persisted identity-success baselines: 74
- Completed D2/identity comparisons: 72
- Maximum completed objective absolute difference: 0.010903565335723786
- Completed-comparison hard-gate regressions: 0
- D1 fixed reference cases: 10
- Available repeatability cases pass three-process gates: `True`
- Frozen and held-out repeat targets available: `False`

D1 is reference-only and does not affect D2 selection. Covariance and rate
differences are diagnostic when both points are hard-valid and the predeclared
physical objective quality gate passes. Persisted baselines do not expose full
covariance or beampattern arrays, so those two differences are reported as
`NOT_EXPOSED_BY_PERSISTED_BASELINE` rather than inferred.

## Runtime And Tests

- Audit runner elapsed: `22568.669096946716` seconds
- Runtime budget: `43200` seconds
- Runtime safe stop: `False`
- Tests: `{"compilation": {"errors": 0, "failed": 0, "passed": true}, "established_regression": {"collected": 236, "errors": 0, "failed": 0, "junit_time_seconds": 20.222, "passed": 236, "skipped": 0, "warnings": 2, "xfailed": 0}, "focused": {"collected": 16, "errors": 0, "failed": 0, "junit_time_seconds": 15.873, "passed": 16, "skipped": 0, "warnings": 0, "xfailed": 0}, "full_suite": {"collected": 670, "errors": 0, "failed": 0, "junit_time_seconds": 506.114, "passed": 666, "skipped": 4, "warnings": 3, "xfailed": 0}, "schema_version": "stage2_d2_static_scaling_audit_tests_v1"}`

## Candidate Contract

The proposed non-production contract is `mode_specific_v9_scaled_identity`
with basis `identity_zero_slack_static_block_equilibrated`. It keeps the
physical covariance basis, mathematical objective, constraints, Phase I,
factorization, and hard postchecks unchanged. It permits no dynamic basis
selection, retry, fallback, or result-dependent selection. No checkpoint was
migrated and D2 was not installed in production.

## Restrictions And Limitations

Update 12 was not resumed. Steps 44-46 were not consumed. No transition was
collected, no GAE/return computation ran, no actor or critic optimizer step ran,
and no checkpoint 012 was created. This diagnostic audit does not establish
training convergence or policy superiority.
