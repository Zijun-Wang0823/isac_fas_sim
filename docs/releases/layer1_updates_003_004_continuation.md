# Layer-1 Updates 003-004 Continuation

This is a bounded continuation smoke from validated checkpoint 002. It does not
establish convergence or policy improvement.

## 1. Initial Git And Authentication

The run started on `codex/scaled-phase1-updates-3-4` with origin
`https://github.com/Zijun-Wang0823/isac_fas_sim.git`. Remote read and push
dry-run authentication passed before training.

## 2. Baseline PASS_UPDATE2 Publication

Baseline commit `198f7ac3c8c898e59a085d6f2fff05b624e1174e` was pushed and
verified on `codex/scaled-phase1-updates-3-4` before update 3.

## 3. Starting Checkpoint 002

Checkpoint 002 independently reloaded with actor/critic optimizer counters 2/2,
an empty rollout, and realized-factorized-HBF reward authority. Actor and critic
parameter hashes were `0ddc43a466c2e36dccbffa64246876af67430d85f7571de9eba1dd08442da1f9`
and `5fe887c5f33318b278f2b8277e8599c899b39aaab72ac9d4c64caf46cba995b2`.

## 4. Frozen Identities

| Identity | Value |
| --- | --- |
| Physical | `1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f` |
| M3 | `c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3` |
| Frozen A2 | `50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9` |
| M4 | `02f4c75dac6497756407530d3758d8c746589ede29f158a19621f5b5dd88a17d` |
| M4 schema | `mode_specific_v6` |
| Training source tree | `ed04d20bca1fdac8df35fcaf1a03377929922eb0aeb703667a7761a0c6bc7692` |

All frozen identities matched the checkpoint-002 contract.

## 5. Update 3 Rollout And Optimizer

Update 3 completed four fresh transitions, eight fast intervals, one critic
step, and one actor step. The rollout was consumed exactly once and cleared.
Actor/critic counters advanced from 2/2 to 3/3.

## 6. Update 4 Result

Update 4 stopped on its first fresh transition before any optimizer step. The
terminal exception was `RuntimeError: null HBF utility cannot enter on-policy
rollout`. Interval 0 failed the HBF relative-fairness postcheck; interval 1
passed. The partial rollout was forbidden from training.

## 7. Fresh On-Policy Proof

Update 3 used four unique transition hashes that were checked against update 2.
Update 4 used a new state at global step 12. Off-policy replay was disabled,
duration was executed as 2, and the externally forced duration branch was
masked from the policy gradient.

## 8. Actor And Critic Losses

Update-3 actor loss was `0.08550240714913797`; critic loss was
`0.14319855344161941`. Both were finite. Update 4 performed no neural update.

## 9. Gradients And Parameter Deltas

All actor and critic gradients were finite. Key update-3 values were:

| Branch/layer | Gradient norm | Parameter delta L2 |
| --- | ---: | ---: |
| Actor total | 1.7113796212794505 | 0.03099458716425495 |
| Position head | 0.7143292019793187 | 0.0012802800445221092 |
| Position log std | 0.026102831955052558 | 0.00013475269567173056 |
| Position trunk | 0.001210708615250235 | 0.010697389760138147 |
| Stay head | 0.4347376373717721 | 0.0006254192790514286 |
| Duration head | 0.0 | 0.0 |
| Stay/duration trunk | 1.4929415133658686 | 0.029054808414248665 |
| Critic total | 4.571984987088829 | 0.23546803248510462 |

The duration-head zeros are expected because the duration learning term was
masked. Full layer-level norms and deltas are in the local CSV evidence.

## 10. Position-Trunk Continuity

The position head, log standard deviation, and trunk all had finite nonzero
gradients. The position-trunk parameter delta was finite and nonzero, so the
continuity gate passed.

## 11. Policy Action And Projection Trends

Mean stay probability changed from `0.43632189447848396` at checkpoint 002 to
`0.40813242130925076` in update 3. Sampled-stay fraction changed from 0 to
0.25. Mean displacement increased from `1.3413709780229086e-05` m to
`0.0008657084562932406` m; all sampled actions were projected. The failed
update-4 action had stay probability `0.4260058683754316`, mean displacement
`0.0011528948791336016` m, and maximum displacement `0.005812394526964488` m.

## 12. Phase-I Use And Runtime

Update 3 invoked Phase-I on all eight intervals. Zero-slack and recovery
fractions were both 1. Mean Phase-I, Phase-II, and total M4 runtimes were
`6.03994309999689`, `19.31339144999947`, and `25.35333454999636` seconds.
The failed update-4 transition invoked Phase-I on both intervals with zero
slack; only one interval recovered.

## 13. Direct, Cold, And Fallback Use

Update-3 direct/cold/fallback fractions were 1/0/0. For the failed update-4
transition they were 0.5/0/0.5. The failed interval rejected primary and cold
candidates on relative fairness, then rejected fallback on a material PSD
postcheck failure.

## 14. Physical And HBF Safety

All four accepted update-3 transitions and both matched evaluations had gamma
and active-user rate fractions 1, valid raw and factorized power, valid
factorization, realized-HBF metric availability and authority, and zero invalid
log2 warnings. The null-HBF update-4 interval was rejected before training.

## 15. Matched Rewards And Sensing

| State | Top reward | Sensing utility | Reward change vs checkpoint 002 |
| ---: | ---: | ---: | ---: |
| 2 | 0.23059225606883285 | 0.24016580588363307 | 0.37863858389239624 |
| 1 | 0.26484851903339096 | 0.27364128030031576 | 0.21442392322951107 |

These are safety observations, not an improvement claim.

## 16. Policy-Degradation Guard

The update-3 mean matched reward change was `0.29653125356095367`; neither the
all-states 40% decline gate nor the consecutive-mean 30% decline gate fired.
Update 4 did not complete and has no matched guard result.

## 17. Checkpoint Reloads

Checkpoint 003 independently reloaded with empty rollout. Actor and critic
parameter hashes were `d4dc939526f502d9e2a2238f7c5918e8fc605aea29f727519735a65945c75eeb`
and `3ac87c7c0ad9d4617c6ec9d68a5dea09d5d34b8051ad4bb92a7539f8c06ff765`.
Checkpoint 004 was not created.

## 18. Runtime Breakdown

Checkpoint-002 matched evaluation took `1239.58367979998` s. Update-3 rollout,
matched evaluation, pure neural update, and total cycle took
`1339.195164200035`, `494.2965129999793`, `0.0373987999628298`, and
`1834.2099376000115` s. The failed update-4 transition spent
`252.04161140002543` s in M4 and `118.46992010006215` s in queue/switching.

## 19. Tests

Post-run compilation passed. The focused suite passed 132 tests; the established
legacy HBF/partial-service subset passed 62 tests. Warnings were limited to the
intentional synthetic invalid-log2 test and the expected CVXPY warning in the
explicit zero-power infeasibility test.

## 20. Git Diff Check

Final `git diff --check` is required immediately before publication and is
reported with the final Git result.

## 21. Files Excluded From Git

Checkpoint 003, NPZ/PKL state, the 128 MB full replay package, raw run traces,
and caches remain local. Their paths, sizes, and SHA-256 hashes are preserved in
`layer1_updates_003_004_local_artifact_manifest.json`.

## 22. Final Commit

The final controlled-failure commit is reported after it is created; embedding
its own hash in this tracked report would be self-referential.

## 23. Remote Branch And Push

The dedicated branch is `codex/scaled-phase1-updates-3-4`. Final remote hash
verification is reported after push.

## 24. Pull Request

The GitHub CLI is unavailable. A verified pushed branch satisfies the prompt.

## 25. Final Classification

`FAIL_NUMERICAL_OR_SAFETY`

## 26. Later Updates 5-10

Not authorized. Formal training is also not authorized.

## Artifact Repair Note

The first failure-export attempt wrote the full replay package, then masked the
physical failure because `derive_rate_domain_rows` was called without its
required config. The exporter was repaired and the missing JSON/CSV evidence was
reconstructed from the saved replay package. No environment transition or
optimizer step was re-executed. The replay SHA-256 is
`54fc32687d981b27e97bb9bd2fb3ae0fa7d5283400b2f230b52295b2f55abbab`.
