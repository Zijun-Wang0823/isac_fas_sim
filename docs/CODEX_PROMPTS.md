# CODEX_PROMPTS.md

Use these prompts one at a time.

## Prompt for Milestone 0

```text
Read AGENTS.md and docs/FORMULATION.md.

Implement Milestone 0 only.
Create the project skeleton, pyproject.toml, README.md, configs/default.yaml, and package __init__.py files.
Do not implement simulation logic yet.
Run pytest and report changed files.
```

## Prompt for Milestone 1

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 1 only.
Create or update core/config.py, core/types.py, configs/default.yaml, and tests/test_types_and_config.py.
Define SystemConfig and the required dataclasses.
Validate all required shapes and config constraints.
Run pytest tests/test_types_and_config.py and fix errors.
Report changed files, added classes, test result, and remaining assumptions.
```

## Prompt for Milestone 2

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 2 only.
Create core/ports.py, core/timing.py, and tests/test_ports.py.
Implement discrete port validation, index-to-coordinate mapping, Hungarian matching, and switching cost.
Do not implement channel, scheduler, FD, HBF, or RL.
Run pytest tests/test_ports.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 3

```text
Read AGENTS.md, docs/FORMULATION.md, docs/CODEX_MILESTONES.md, and docs/CHANNEL_IMPLEMENTATION.md.

Implement Milestone 3 only.
Create channels/geometry.py, channels/wideband_nearfield.py, and tests/test_channels.py.
Implement deterministic selected-placement wideband near-field CSI generation.
Return ChannelBatch with h, a, H, A.
Do not implement scheduler or FD here.
Run pytest tests/test_channels.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 4

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 4 only.
Create policies/feature_extractors.py, policies/csi_aware_scheduler.py, and tests/test_scheduler.py.
Implement CSISummaryFeatures extraction and HeuristicCSIAwareScheduler.
The scheduler must use compressed features only, not Re(h), Im(h), Re(a), or Im(a) as full input.
Run pytest tests/test_scheduler.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 5

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 5 only.
Create solvers/fd_sdp.py and tests/test_fd_sdp.py.
Implement covariance-level FD SDP with CVXPY.
Use cp.real(cp.trace(...)) for every trace expression.
Do not include tau_sw, E_sw, eta_wall, or cycle_time in the solver.
Run pytest tests/test_fd_sdp.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 6

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 6 only.
Create solvers/covariance_factor.py, core/metrics.py, and tests/test_factor_and_metrics.py.
Implement EVD factorization, column slices, active metrics, and wall-clock metrics.
Run pytest tests/test_factor_and_metrics.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 7

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 7 only.
Create envs/protocol_env.py, main_debug_pipeline.py, and tests/test_protocol_env.py.
Implement one complete slow epoch without HBF by using FD factors as implemented factors.
Run pytest tests/test_protocol_env.py and python main_debug_pipeline.py.
Fix errors and report changed files and test results.
```

## Prompt for Milestone 8

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 8 only.
Create solvers/hbf_als.py and tests/test_hbf.py.
Implement the initial HBF approximation with fixed analog matrix and LS baseband update.
Preserve column slices and power normalization.
Run pytest tests/test_hbf.py and fix errors.
Report changed files and test result.
```

## Prompt for Milestone 9

```text
Read AGENTS.md, docs/FORMULATION.md, and docs/CODEX_MILESTONES.md.

Implement Milestone 9 only.
Create top manager and neural scheduler smoke-test implementations.
Do not run large training.
Top manager must use discrete masked categorical port heads and categorical duration head.
Neural scheduler must use CSISummaryFeatures, not full complex CSI vectors.
Run pytest tests/test_policies_smoke.py and fix errors.
Report changed files and test result.
```
