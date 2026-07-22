# M4 frozen-A2 Tier-1 pass

Generated: `2026-07-19T06:55:15.402913+00:00`

## Frozen identities

- Continuous physical: `1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f`
- M3: `c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3`
- M4 effective: `6cb1bf1f4518db7ccc833abc9db84d39efe6f3b73af74df0c18ae44fc2abf18b`
- Frozen A2: `50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9`
- Tier-1 manifest: `32a604422ee582ae6663f44b67ae00a015b3438f47b174a7e1180aa5463478a6`

## Verdict

Tier-1: **PASS**.
Tests: `390` passed.
Historical missing audit margins are recorded as `not_recorded`; the 18 intervals were not rerun for audit-only backfill.

## Tier-2 command

```powershell
.\.venv\Scripts\python.exe -m diagnostics.qos_aware_hbf_diagnostic --tier tier2 --modes fixed_direction_rank_one_communication_repair,fixed_analog_full_covariance_sensing_first --source-csv runs\layer1_continuous_16rf\20260715_rate_decomposition_and_calibration\power_consistent_user_rate_feasibility_results.csv --run-dir runs\layer1_continuous_16rf\20260720_m4_frozen_a2_tier2 --duration 2 --trajectory-warmup-duration 2 --analog-config runs\layer1_continuous_16rf\20260718_m4_analog_refinement\screening\frozen_analog_config.yaml
```

No calibration or training is authorized by this release note.
