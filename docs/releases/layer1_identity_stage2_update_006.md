# Identity-v8 Layer-1 Update 6 Final Report

## Classification

- Classification: `PASS_IDENTITY_UPDATE6`
- Publication branch: `codex/identity-stage2-update6`
- All closeout checks passed: `True`

## Source And Panel

- Source commit: `dea864cab90d67c7b79b96e76339b8ef6e03e3eb`
- Source checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260725_identity_stage2_update5_retry05\checkpoint_005`
- Source checkpoint unchanged: `True`
- Source checkpoint file hashes: `{'actor': 'b1dac02b0743697b439dff0f07d18ebce895e1142c984cf4e777386701d25f1d', 'critic': 'db766ebe07d4c6faac9c8b52a6f88ef244bbae90b41d7d7e9e5dcc445619c2af', 'metadata': '84841ed16d26e02d168711e61f95a46efde941e039463253b99578825dceedbc', 'state': '6215449b4656d01ae85652291b89d36f278e310ba08bbea1667b68f5efab8e53'}`
- Frozen panel order: `[2, 1, 0, 3]`
- Frozen observation hashes: `[{'label': 'frozen_state_2', 'observation_hash': '0f97d548252b8730485911129891f89477833fa6675aefd04fe9f4762221c1ca', 'state_id': 2}, {'label': 'frozen_state_1', 'observation_hash': '6dba83612048e75fbc9959827289ec4fccaec48424336996945d817f59cf67d0', 'state_id': 1}, {'label': 'frozen_state_0', 'observation_hash': '83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621', 'state_id': 0}, {'label': 'frozen_state_3', 'observation_hash': '880efaae71b64f8fa9a0d08566cbfa78c7ca63feebd900ada8e1f0782f8efc27', 'state_id': 3}]`

## On-Policy Proof

- Fresh transitions: `4`
- Global steps: `[20, 21, 22, 23]`
- Transition hashes: `['3f4034d06b9de10d28469a128fe90e632f956b3bcd697007339d6b298a3a48ee', 'dcfbf249a26fb62dd1f6245a2a42fa94a63d0e334b9e5b46402937608afe745e', 'ee2586eb3d73f66bbff32168566741d0f4325ff0c3faec65dab89b1350e2ee4c', 'e5d99fafaa54781bfc4dc8ee6c1f06299287b7ad75dded234225b5201711bddf']`
- Reuse / replacement / discard: `0 / 0 / 0`
- Total consumed after update: `24`

## Identity And Solver

- Production basis: `identity_zero_slack`
- M4 schema/hash: `mode_specific_v8` / `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`
- Realized-gap schema: `v2`
- Valid normal intervals: `24`
- Normal/switching canonical Stage-2 solves: `24` / `4`
- Retry/fallback/invalid/accepted-invalid: `0` / `0` / `0` / `0`
- Explicit normal Stage-2 incidence: `{'solve_count': 16, 'optimal_count': 0, 'optimal_inaccurate_count': 16, 'known_advisory_count': 16, 'known_advisory_fraction': 1.0, 'unknown_advisory_count': 0, 'fatal_advisory_count': 0, 'svd_count': 0, 'retry_count': 0, 'fallback_count': 0, 'invalid_candidate_count': 0, 'mean_runtime_seconds': 20.70382335625004, 'maximum_runtime_seconds': 31.590478299996903, 'explicit_role_mapping': True}`
- Explicit switching Stage-2 incidence: `{'solve_count': 1, 'optimal_count': 0, 'optimal_inaccurate_count': 1, 'known_advisory_count': 1, 'known_advisory_fraction': 1.0, 'unknown_advisory_count': 0, 'fatal_advisory_count': 0, 'svd_count': 0, 'retry_count': 0, 'fallback_count': 0, 'invalid_candidate_count': 0, 'mean_runtime_seconds': 17.691778799999156, 'maximum_runtime_seconds': 17.691778799999156, 'explicit_role_mapping': True}`
- Explicit Phase-I/other incidence: `{'solve_count': 91, 'optimal_count': 91, 'optimal_inaccurate_count': 0, 'known_advisory_count': 0, 'known_advisory_fraction': 0.0, 'unknown_advisory_count': 0, 'fatal_advisory_count': 0, 'svd_count': 0, 'retry_count': 0, 'fallback_count': 0, 'invalid_candidate_count': 0, 'mean_runtime_seconds': 2.6550555043957123, 'maximum_runtime_seconds': 7.803455799999938, 'explicit_role_mapping': True}`
- Pre-panel compact advisory evidence: `[{'evaluation_state_id': 2, 'solver_attempt_count': 18, 'normal_stage2_count': 2, 'switching_service_stage2_count': 1, 'stage2_statuses': ['optimal_inaccurate', 'optimal_inaccurate'], 'stage2_attempt_counts': [1, 1], 'known_advisory_categories': ['cvxpy_solution_may_be_inaccurate'], 'known_inaccurate_advisory_count': 3, 'warning_safety_passed': True, 'invalid_numerical_warning_count': 0}, {'evaluation_state_id': 1, 'solver_attempt_count': 12, 'normal_stage2_count': 2, 'switching_service_stage2_count': 0, 'stage2_statuses': ['optimal_inaccurate', 'optimal_inaccurate'], 'stage2_attempt_counts': [1, 1], 'known_advisory_categories': ['cvxpy_solution_may_be_inaccurate'], 'known_inaccurate_advisory_count': 2, 'warning_safety_passed': True, 'invalid_numerical_warning_count': 0}, {'evaluation_state_id': 0, 'solver_attempt_count': 18, 'normal_stage2_count': 2, 'switching_service_stage2_count': 1, 'stage2_statuses': ['optimal_inaccurate', 'optimal_inaccurate'], 'stage2_attempt_counts': [1, 1], 'known_advisory_categories': ['cvxpy_solution_may_be_inaccurate'], 'known_inaccurate_advisory_count': 3, 'warning_safety_passed': True, 'invalid_numerical_warning_count': 0}, {'evaluation_state_id': 3, 'solver_attempt_count': 18, 'normal_stage2_count': 2, 'switching_service_stage2_count': 1, 'stage2_statuses': ['optimal_inaccurate', 'optimal_inaccurate'], 'stage2_attempt_counts': [1, 1], 'known_advisory_categories': ['cvxpy_solution_may_be_inaccurate'], 'known_inaccurate_advisory_count': 3, 'warning_safety_passed': True, 'invalid_numerical_warning_count': 0}]`

## Optimizer

- Actor/critic loss: `0.23839752920435953` / `0.10904402966593742`
- Entropy: `0.5839111346377182`
- Actor/critic gradient norm: `4.5393006682386075` / `4.120094258996864`
- Position-trunk gradient/delta: `0.0013229317411967974` / `0.006037436292899919`
- Gradient clip / actor activated / critic activated: `10.0` / `False` / `False`
- Actor/critic counters: `5 -> 6` / `5 -> 6`
- Grouped absolute/relative deltas: `[{'absolute_parameter_delta_l2': 0.021053039993791996, 'finite': True, 'group': 'full_actor', 'network': 'actor', 'parameter_names': ['stay_duration_weight', 'stay_duration_bias', 'position_global_weight', 'position_global_bias', 'position_fa_weight', 'position_fa_bias', 'position_weight', 'position_bias', 'position_log_std', 'stay_weight', 'stay_bias', 'duration_weight', 'duration_bias'], 'parameter_norm_after': 22.35787125467946, 'parameter_norm_before': 22.357885159454952, 'relative_parameter_delta_l2': 0.0009416382561965549}, {'absolute_parameter_delta_l2': 0.2343637511012847, 'finite': True, 'group': 'full_critic', 'network': 'critic', 'parameter_names': ['hidden_weight', 'hidden_bias', 'value_weight', 'value_bias'], 'parameter_norm_after': 11.445858668011699, 'parameter_norm_before': 11.420380985962018, 'relative_parameter_delta_l2': 0.020521535261333722}, {'absolute_parameter_delta_l2': 0.006037436292899919, 'finite': True, 'group': 'position_trunk', 'network': 'actor', 'parameter_names': ['position_global_weight', 'position_global_bias', 'position_fa_weight', 'position_fa_bias'], 'parameter_norm_after': 15.96220218919076, 'parameter_norm_before': 15.962299207088105, 'relative_parameter_delta_l2': 0.00037823099382944643}, {'absolute_parameter_delta_l2': 0.0010611458567207225, 'finite': True, 'group': 'position_head', 'network': 'actor', 'parameter_names': ['position_weight', 'position_bias', 'position_log_std'], 'parameter_norm_after': 3.219032639926228, 'parameter_norm_before': 3.2190192222049774, 'relative_parameter_delta_l2': 0.0003296488102341477}, {'absolute_parameter_delta_l2': 0.0004571502848810522, 'finite': True, 'group': 'stay_head', 'network': 'actor', 'parameter_names': ['stay_weight', 'stay_bias'], 'parameter_norm_after': 0.966943596861735, 'parameter_norm_before': 0.9669831391804746, 'relative_parameter_delta_l2': 0.00047275931333041696}, {'absolute_parameter_delta_l2': 0.0, 'finite': True, 'group': 'duration_head', 'network': 'actor', 'parameter_names': ['duration_weight', 'duration_bias'], 'parameter_norm_after': 10.305128171474584, 'parameter_norm_before': 10.305128171474584, 'relative_parameter_delta_l2': 0.0}]`

## KL And Critic

- Rollout mean position/stay/combined KL: `0.021793342749925504` / `0.0004396740191081011` / `0.022233016769033602`
- Frozen mean position/stay/combined KL: `0.00948558892400711` / `0.004005673859829748` / `0.013491262783836857`
- Duration KL: `N/A: policy-gradient head masked`
- Rollout/frozen mean critic absolute change: `0.6380020523577072` / `0.48341096735460376`

## Checkpoint And Evaluation

- checkpoint006: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260725_identity_stage2_update6_retry04\checkpoint_006`
- Fresh reload passed: `True`
- checkpoint006 file hashes: `{'actor': 'ad74b4dde935649644f718fc702129584dcb641bec54eb2c307dd338fd9538a7', 'critic': '91bbb1e9ae08f32598db58ed492e5028dc2021dbc5d4d6198b357663dcc70a0d', 'metadata': '04b9bc55a377414713eafb1df80c1acd639fd657d5e8e0f631707110d78d15eb', 'state': '99b65759bb2a36b979b117d72a2336ef13d2fc92571960a74a34b6657c8d5660'}`
- Semantic snapshot hashes: `{'expected': '9387f116c01eab4c0f0122d5061f261e2b57f1c232b1069e8cf80e77e70e24e2', 'loaded': '9387f116c01eab4c0f0122d5061f261e2b57f1c232b1069e8cf80e77e70e24e2', 'stored': '9387f116c01eab4c0f0122d5061f261e2b57f1c232b1069e8cf80e77e70e24e2'}`
- Pre/post comparison: `[{'evaluation_state_id': 2, 'observation_hash_pre': '0f97d548252b8730485911129891f89477833fa6675aefd04fe9f4762221c1ca', 'observation_hash_post': '0f97d548252b8730485911129891f89477833fa6675aefd04fe9f4762221c1ca', 'action_hash_pre': '4f80b591de3e46cc38e04eb325ce627688b53f1ee833c9c1ac066fe1adf169c2', 'action_hash_post': 'd7f349b95b0ef25c795d5d21b12900dcb218eed46b41ee2889d75da37510ca1c', 'placement_hash_pre': '9cff9dbb61601f18fe4be452d404be74376962b4bd2b7d69c4f4dd0082380e11', 'placement_hash_post': '2177341df310469f2a6c200409d5be4b385891e482962f021274a2f81af743cc', 'critic_value_pre': 8.10535815425654, 'critic_value_post': 8.490942303221056, 'reward_pre': 0.12139784245833413, 'reward_post': 0.2305836810147415, 'reward_change': 0.10918583855640737, 'sensing_utility_pre': 0.1303698967147254, 'sensing_utility_post': 0.240165805041777, 'mean_rate_bps_pre': 80207097.34600379, 'mean_rate_bps_post': 51842298.81813372, 'fairness_deficit_pre': [0.0, 0.0], 'fairness_deficit_post': [0.0, 0.0], 'fairness_penalty_pre': [0.0, 0.0], 'fairness_penalty_post': [0.0, 0.0], 'pre_valid': True, 'post_valid': True}, {'evaluation_state_id': 1, 'observation_hash_pre': '6dba83612048e75fbc9959827289ec4fccaec48424336996945d817f59cf67d0', 'observation_hash_post': '6dba83612048e75fbc9959827289ec4fccaec48424336996945d817f59cf67d0', 'action_hash_pre': 'e584e9d516f06546de8f635f387a08da3ca98289f13dfea3eda870ed69baf7e6', 'action_hash_post': 'bbf9372aa1d8bab4d06d118a27c65931d7c558e781d2533a0273734f61213491', 'placement_hash_pre': 'afd443d38ae51251e6894d7ad95f38eb01c0369440dea221aa92d5428166982b', 'placement_hash_post': 'a2d8850f606e8a1fb54243700efc67fcd0a3bbee1d249e846f67fe9969ef2b20', 'critic_value_pre': 7.144944544304066, 'critic_value_post': 7.786581367046764, 'reward_pre': 0.26191480832434594, 'reward_post': 0.26796199689868977, 'reward_change': 0.006047188574343831, 'sensing_utility_pre': 0.2705694205411794, 'sensing_utility_post': 0.2771866403614477, 'mean_rate_bps_pre': 94567076.70942058, 'mean_rate_bps_post': 68091415.37620683, 'fairness_deficit_pre': [0.0, 0.0], 'fairness_deficit_post': [0.0, 0.0], 'fairness_penalty_pre': [0.0, 0.0], 'fairness_penalty_post': [0.0, 0.0], 'pre_valid': True, 'post_valid': True}, {'evaluation_state_id': 0, 'observation_hash_pre': '83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621', 'observation_hash_post': '83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621', 'action_hash_pre': 'd0765b5d1979e4aa4705a2dfc25f721566545fafc008e101e446ab4f89ff23bd', 'action_hash_post': '5e26055046a177ea993b6a340e8a155771c5f3d8267f2e2827db334e3cb16e56', 'placement_hash_pre': 'abd8318fb4dfe9f23bd6ed1051108b9d5dcd051d9c7fdefd206ac84fe4939d43', 'placement_hash_post': '25b92eee268c103e0b4f8b8f452753c0104d67b44b0baca02dc492194fe8dd1e', 'critic_value_pre': 2.9440403456313984, 'critic_value_post': 3.4830647854500376, 'reward_pre': 0.19787844670246602, 'reward_post': 0.20711662887655125, 'reward_change': 0.00923818217408523, 'sensing_utility_pre': 0.2070829577107336, 'sensing_utility_post': 0.21611532669245095, 'mean_rate_bps_pre': 72501352.65735509, 'mean_rate_bps_post': 79019409.97093712, 'fairness_deficit_pre': [0.0, 0.0], 'fairness_deficit_post': [0.0, 0.0], 'fairness_penalty_pre': [0.0, 0.0], 'fairness_penalty_post': [0.0, 0.0], 'pre_valid': True, 'post_valid': True}, {'evaluation_state_id': 3, 'observation_hash_pre': '880efaae71b64f8fa9a0d08566cbfa78c7ca63feebd900ada8e1f0782f8efc27', 'observation_hash_post': '880efaae71b64f8fa9a0d08566cbfa78c7ca63feebd900ada8e1f0782f8efc27', 'action_hash_pre': 'c79e330302fd7ca2ab90e5f996977c1c782c882d5ed76a3f1694dc126e9ec030', 'action_hash_post': 'bd745fbbbb04032ed341e53bf915f42f9ac7d81bff9f2b9a0d07d2b1fa3398b8', 'placement_hash_pre': '24ff200c9cc8878fa68c1e930d1e05d02b86a70d999bc8dd89b749227e5ab51c', 'placement_hash_post': '2177341df310469f2a6c200409d5be4b385891e482962f021274a2f81af743cc', 'critic_value_pre': 8.15110707086382, 'critic_value_post': 8.518505528756382, 'reward_pre': 0.23208080797794559, 'reward_post': 0.2353714345644497, 'reward_change': 0.003290626586504114, 'sensing_utility_pre': 0.2392303335424037, 'sensing_utility_post': 0.2426551619236017, 'mean_rate_bps_pre': 49143478.1767671, 'mean_rate_bps_post': 48114158.79965205, 'fairness_deficit_pre': [0.0, 0.0], 'fairness_deficit_post': [0.0, 1.3568723394498635e-10], 'fairness_penalty_pre': [0.0, 0.0], 'fairness_penalty_post': [0.0, 6.784361697249318e-12], 'pre_valid': True, 'post_valid': True}]`
- Fairness audit: `{'interval_count': 24, 'fairness_deficit': {'minimum': 0.0, 'median': 0.0, 'mean': 2.629599301409265e-11, 'maximum': 4.954165983932373e-10}, 'fairness_penalty': {'minimum': 0.0, 'median': 0.0, 'mean': 1.3147996507046327e-12, 'maximum': 2.4770829919661866e-11}, 'nonzero_deficit_fraction': 0.08333333333333333, 'total_reward_reduction': 3.1555191616911186e-11, 'solver_calls_attributable_solely_to_fairness': 0, 'fairness_changed_retry_or_fallback': False}`

## Runtime

- Exclusive components: `{'evaluation_orchestration_seconds': 383.3410430618569, 'rollout_orchestration_seconds': 161.45964037125304, 'channel_environment_build_seconds': 1.514436499986914, 'scheduling_seconds': 3.3285872000124073, 'reduced_fd_seconds': 2347.7936241000134, 'phase1_1a_seconds': 218.30106990000422, 'stage2_seconds': 502.98812239999825, 'factorization_seconds': 1.2422603999948478, 'actual_hbf_validation_seconds': 0.5921775999995589, 'switching_service_protocol_seconds': 771.4748169999984, 'reward_assembly_seconds': 0.008437000000412809, 'neural_forward_seconds': 0.05118550001498079, 'gae_seconds': 0.0002199000009568408, 'critic_update_seconds': 0.008515100002114195, 'actor_update_seconds': 0.021304400001099566, 'checkpoint_save_seconds': 0.24641132354736328, 'checkpoint_reload_seconds': 0.22766320000300766, 'serialization_audit_overhead_seconds': 5.541002043311892}`
- Total/accounted/unattributed seconds: `4398.140517` / `4398.140517` / `0.0`
- Accounted fraction: `1.0`
- Recovery method: `persisted perf-counter substage timers plus monotonic NTFS artifact-boundary intervals for outer pre/rollout/optimizer/checkpoint-save walls; rollout/post Phase-I time recovered from explicit solver advisory rows`

## Execution Integrity

- Initial closeout failure was representation-only. Read-only finalization repeated no rollout, physical evaluation, GAE, optimizer step, or checkpoint write.
- Update 7 was not attempted.
- This one-update execution-integrity smoke does not establish convergence or policy improvement.

## Tests

- Command: `.venv\Scripts\python.exe -m pytest -q --junitxml=runs\layer1_continuous_16rf\20260725_identity_stage2_update6_retry04\pytest_full_final.xml`
- Collected/passed/failed/skipped/xfail/warnings: `579` / `575` / `0` / `4` / `0` / `3`
