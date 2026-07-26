# Identity-v8 Controlled Mini-Pilot: Updates 8-10

**Primary classification:** `EARLY_STOP_AFTER_UPDATE9`

Updates 8 and 9 passed. Update 10 was interrupted after two atomic transitions and was not persisted or restarted; checkpoint_009 is the last valid checkpoint.

## Source And Protection

- Source commit: `b37491949e07ff4c60c0b3728bbc36847b4930eb`
- Explicit checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_update7_retry02\checkpoint_007`
- Source hashes: `{'actor': '3dc6a5f729b7aef711c2d366f95558eacbbe0d3446b2489591920ff7f37bc340', 'critic': '7f3a4e7c11b5353900adb69e7676221baa4cb8c5e71fb2587e0706ef6ca2f895', 'metadata': 'a9f75ebe35fe20e216b9873fbbc07d5f6d22240cff4a6db62b01faa4eb83753a', 'state': 'f2570a43487520908110ce9c1dc10b1dc83cf23af9234ecab3323d86a1628a52'}`
- Checkpoint 007 unchanged: `True`
- Cached Update-7 panel verified with zero physical pre-panel reruns.
- Production identity: `identity_zero_slack`, `mode_specific_v8`, `87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0`, gap `v2`.

## Update 8

- Steps: `[28, 29, 30, 31]`
- Transition hashes: `['c27d7e7c22277e71da7edcced2ab3bdaf2bcd17f3b90e5eb6cb40ec17f9f5983', 'cb51b24eb4c57dfb89163a720e2456e10450493e5fec209a2de852afd5130769', 'e5d61d1748f9e2ecf3584f6ed31225c8d5545d44f73b5b5521e3cf7bf0bdbf24', '33f44363e8a7489de8d713581bf948763ac023d5058066818b4e2b84446c6b57']`
- Checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_minipilot_008_010_retry02\update_008\checkpoint_008`
- Checkpoint hashes: `{'actor': 'e28e522535022b168d409b2bfba44626cffda7b869e49524d2cd17be02a84745', 'critic': '3b5ca420a2209878453d7b0079ea31a9cedda16116ca59bdba1c51caf47be30c', 'metadata': '504986ea7834fc1a712870c1ab3529a0846d0dc4a93d77eb5370b1e52d546122', 'state': '89a98b0a885a7fd87b81c85660d5e4b66b53334117b69306ebd3edb1336c995c'}`
- Optimizer counters: actor `7->8`, critic `7->8`.
- Losses actor/critic: `0.07327377202005349` / `0.09199277146088827`.
- Gradient norms actor/critic/position trunk: `1.6166469880383072` / `3.741676244686384` / `0.0014312246215038597`.
- Parameter groups: `{'full_actor': {'absolute_delta_l2': 0.012166189776985989, 'relative_delta_l2': 0.0005441592403253662, 'finite': True}, 'full_critic': {'absolute_delta_l2': 0.23183683929680815, 'relative_delta_l2': 0.0202018415765993, 'finite': True}, 'position_trunk': {'absolute_delta_l2': 0.004336957623359932, 'relative_delta_l2': 0.0002717050901285878, 'finite': True}, 'position_head': {'absolute_delta_l2': 0.0008253429482508153, 'relative_delta_l2': 0.00025639305065795087, 'finite': True}, 'stay_head': {'absolute_delta_l2': 0.0002319874423422831, 'relative_delta_l2': 0.0002399249841485239, 'finite': True}, 'duration_head': {'absolute_delta_l2': 0.0, 'relative_delta_l2': 0.0, 'finite': True}}`
- Critic MSE pre/post/ratio: `0.18398554292177646` / `0.05127519442379278` / `0.27869143199796415`.
- Persistence gate: `True`
- Frozen rewards in order [2, 1, 0, 3]: `[0.2305836810147415, 0.26796199689868977, 0.23983326553404852, 0.2353714345644497]`
- Cumulative frozen mean/max KL from checkpoint_007: `0.006746202626461884` / `0.013215489799156068`.
- Physical checks: `{'interval_count': 16, 'minimum_raw_covariance_eigenvalue': -5.1157314159222355e-25, 'minimum_active_user_rate_margin_bps': 3772139.8226996865, 'minimum_gamma_margin': None, 'minimum_gamma_margin_status': 'NOT_RECORDED_NUMERIC; factorized_hbf_gamma_fraction persisted', 'minimum_gamma_satisfaction_fraction': 1.0, 'minimum_rate_satisfaction_fraction': 1.0, 'all_raw_power_valid': True, 'all_factorized_power_valid': True, 'all_factorization_valid': True, 'all_actual_hbf_authority_confirmed': True}`
- Solver summary: `{'solve_count': 24, 'optimal_inaccurate_count': 24, 'known_advisory_fraction': 1.0, 'mean_runtime_seconds': 18.478345270833717}`; zero SVD, retry, fallback, invalid candidate, accepted-invalid covariance, unknown/fatal advisory, and invalid-log2 warnings.
- Fairness summary: `{'correlations': {'penalty_vs_action_displacement': -0.1429535448695096, 'penalty_vs_pre_fairness_reward': -0.3610506960873078, 'penalty_vs_projection_count': -0.43007225022747, 'penalty_vs_solver_runtime': -0.13237480686305964}, 'fairness_changed_retry_or_fallback': False, 'fairness_deficit': {'maximum': 1.3568723394498635e-10, 'mean': 1.1307269495415529e-11, 'median': 0.0, 'minimum': 0.0}, 'fairness_penalty': {'maximum': 6.784361697249318e-12, 'mean': 5.653634747707765e-13, 'median': 0.0, 'minimum': 0.0}, 'interval_count': 24, 'nonzero_deficit_fraction': 0.08333333333333333, 'solver_calls_attributable_solely_to_fairness': 0, 'target_maximum_deficit_frequency': {'1': 2}, 'total_reward_reduction': 6.7843508588794066e-12}`
- Switching/queue/service: `{'stay_count': 3, 'move_count': 1, 'switching_time_seconds': [0.0, 0.0, 0.0005413203747539633, 0.0], 'switching_energy_joules': [0.0, 0.0, 3.053351246581472e-05, 0.0], 'total_switching_time_seconds': 0.0005413203747539633, 'total_switching_energy_joules': 3.053351246581472e-05, 'total_arrivals_bits': [48000.0, 60000.0, 84000.0, 84000.0, 84000.0, 48000.0], 'total_served_bits': [39966.14771273001, 60000.0, 84000.0, 84000.0, 84000.0, 48000.0], 'total_dropped_bits': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ending_queue_bits_by_transition': [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [8033.852287269994, 0.0, 0.0, 0.0, 0.0, 0.0]], 'all_queue_service_values_finite': True}`
- Detailed runtime: `{'all_checks_pass': True, 'checks': {'all_finite_nonnegative': True, 'reduced_accounted': True, 'reduced_children_within_parent': True, 'rows_present': True, 'switching_accounted': True, 'switching_children_within_parent': True}, 'reduced_fd': {'accounted_fraction': 1.0, 'canonicalization_status': 'NOT_SEPARATELY_EXPOSED; INCLUDED_IN_SOLVE_SEARCH', 'child_sum_seconds': 1691.6394468999788, 'children': {'canonicalization_get_problem_data_seconds': 0.0, 'covariance_assembly_seconds': 3.0000039259903133e-05, 'cvxpy_expression_problem_construction_seconds': 0.4462288999930024, 'decomposition_factorization_seconds': 0.06119999998190906, 'detailed_python_orchestration_seconds': 1680.0939447000128, 'detailed_unattributed_seconds': 0.0, 'input_validation_seconds': 0.0018126999493688345, 'per_rb_solve_search_seconds': 11.026954599976307, 'result_extraction_seconds': 0.007959699971252121, 'tensor_matrix_preparation_seconds': 0.0010017000458901748, 'validation_audit_seconds': 0.00031460000900551677}, 'parent_seconds': 1691.6394468999788}, 'switching_service': {'accounted_fraction': 1.0, 'child_sum_seconds': 243.8316042999504, 'children': {'actual_hbf_validation_seconds': 0.010991600007400848, 'channel_rebuild_seconds': 4.131143199992948, 'detailed_orchestration_seconds': 0.04245349999109749, 'detailed_stage2_seconds': 20.20039209999959, 'detailed_unattributed_seconds': 0.0, 'factorization_seconds': 0.03205480000178795, 'hbf_orchestration_seconds': 204.68176440001116, 'movement_distance_time_energy_seconds': 0.009958400012692437, 'phase1_seconds': 13.689970899984473, 'queue_arrival_service_drop_seconds': 0.0002463999990141019, 'reduced_fd_seconds': 0.7233719999931054, 'reward_contribution_seconds': 0.003569299995433539, 'scheduling_seconds': 0.29353129999071825, 'stage1_seconds': 0.0, 'target_placement_application_seconds': 0.012156399970990606}, 'parent_seconds': 243.8316042999504}}`

## Update 9

- Steps: `[32, 33, 34, 35]`
- Transition hashes: `['33144068e5407503b3a2c2e78c04e1c5770301de289f54376d98b38bfa133d3a', '6779a9250c9b5bd212fd249f5f85bf5409cf3deac6ea84da7f4b4e4f886895d0', '9f2e9509565e3d5e9d26213dc3fe4003581c13e9357a0b8bb05f6ae6232c4706', 'f613aa50369ede6a3be41874a979287bbdd35837368543f935b06db0a83fa871']`
- Checkpoint: `C:\Users\11855\OFDM(2)\OFDM\CrosslayerRL\isac_fas_sim\runs\layer1_continuous_16rf\20260726_identity_stage2_minipilot_008_010_retry02\update_009\checkpoint_009`
- Checkpoint hashes: `{'actor': 'f3644b89656cc403ff5a4f935f124fdd2d70e9a217173930b898a14394e1132e', 'critic': '9afa055584c419d635458169bd3a3e8309d93b6e042ef5af2d551aeae0edda9a', 'metadata': '09fbd08da1902549dae2ced238ccf2d4b68d06e07fc4a0764491413caa22579c', 'state': '8bf5b1b56e4d82d7f4a86f6a48c439eaf4b32d54770eff15d77b73b524fb41ef'}`
- Optimizer counters: actor `8->9`, critic `8->9`.
- Losses actor/critic: `0.01989584210580484` / `0.059590670114273936`.
- Gradient norms actor/critic/position trunk: `0.5206937187952815` / `2.970019083035938` / `0.0013795351620232888`.
- Parameter groups: `{'full_actor': {'absolute_delta_l2': 0.01167679650836782, 'relative_delta_l2': 0.0005222681392571399, 'finite': True}, 'full_critic': {'absolute_delta_l2': 0.22602002947012198, 'relative_delta_l2': 0.019636058882172656, 'finite': True}, 'position_trunk': {'absolute_delta_l2': 0.004163983906656244, 'relative_delta_l2': 0.00026086781844019514, 'finite': True}, 'position_head': {'absolute_delta_l2': 0.0008558945045459939, 'relative_delta_l2': 0.00026588314825756173, 'finite': True}, 'stay_head': {'absolute_delta_l2': 0.00020820916309002835, 'relative_delta_l2': 0.00021533791421000416, 'finite': True}, 'duration_head': {'absolute_delta_l2': 0.0, 'relative_delta_l2': 0.0, 'finite': True}}`
- Critic MSE pre/post/ratio: `0.11918134022854793` / `0.05181276084433574` / `0.43473886721677296`.
- Persistence gate: `True`
- Frozen rewards in order [2, 1, 0, 3]: `[0.2305836810147415, 0.26796199689868977, 0.21433182733309813, 0.2353714345644497]`
- Cumulative frozen mean/max KL from checkpoint_007: `0.02566381476995889` / `0.050643910770591084`.
- Physical checks: `{'interval_count': 16, 'minimum_raw_covariance_eigenvalue': -1.622179052516341e-19, 'minimum_active_user_rate_margin_bps': 3772139.8226996865, 'minimum_gamma_margin': None, 'minimum_gamma_margin_status': 'NOT_RECORDED_NUMERIC; factorized_hbf_gamma_fraction persisted', 'minimum_gamma_satisfaction_fraction': 1.0, 'minimum_rate_satisfaction_fraction': 1.0, 'all_raw_power_valid': True, 'all_factorized_power_valid': True, 'all_factorization_valid': True, 'all_actual_hbf_authority_confirmed': True}`
- Solver summary: `{'solve_count': 24, 'optimal_inaccurate_count': 24, 'known_advisory_fraction': 1.0, 'mean_runtime_seconds': 20.573249624999637}`; zero SVD, retry, fallback, invalid candidate, accepted-invalid covariance, unknown/fatal advisory, and invalid-log2 warnings.
- Fairness summary: `{'correlations': {'penalty_vs_action_displacement': -0.3222311406108182, 'penalty_vs_pre_fairness_reward': 0.018894010647037805, 'penalty_vs_projection_count': -0.3772820922274477, 'penalty_vs_solver_runtime': -0.26536299828094156}, 'fairness_changed_retry_or_fallback': False, 'fairness_deficit': {'maximum': 1.3568723394498635e-10, 'mean': 1.1307269495415529e-11, 'median': 0.0, 'minimum': 0.0}, 'fairness_penalty': {'maximum': 6.784361697249318e-12, 'mean': 5.653634747707765e-13, 'median': 0.0, 'minimum': 0.0}, 'interval_count': 24, 'nonzero_deficit_fraction': 0.08333333333333333, 'solver_calls_attributable_solely_to_fairness': 0, 'target_maximum_deficit_frequency': {'1': 2}, 'total_reward_reduction': 6.7843508588794066e-12}`
- Switching/queue/service: `{'stay_count': 0, 'move_count': 4, 'switching_time_seconds': [0.0005340558579807312, 0.0005543636667286446, 0.0005113163152889039, 0.0005743484625969644], 'switching_energy_joules': [3.2337756752590644e-05, 3.3746196431192396e-05, 3.157288806711359e-05, 3.2431851605473235e-05], 'total_switching_time_seconds': 0.002174084302595244, 'total_switching_energy_joules': 0.00013008869285636987, 'total_arrivals_bits': [60000.0, 36000.0, 120000.0, 48000.0, 48000.0, 96000.0], 'total_served_bits': [68033.85228727, 36000.0, 120000.0, 48000.0, 48000.0, 96000.0], 'total_dropped_bits': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'ending_queue_bits_by_transition': [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], 'all_queue_service_values_finite': True}`
- Detailed runtime: `{'all_checks_pass': True, 'checks': {'all_finite_nonnegative': True, 'reduced_accounted': True, 'reduced_children_within_parent': True, 'rows_present': True, 'switching_accounted': True, 'switching_children_within_parent': True}, 'reduced_fd': {'accounted_fraction': 1.0, 'canonicalization_status': 'NOT_SEPARATELY_EXPOSED; INCLUDED_IN_SOLVE_SEARCH', 'child_sum_seconds': 1690.7025177999603, 'children': {'canonicalization_get_problem_data_seconds': 0.0, 'covariance_assembly_seconds': 3.010002546943724e-05, 'cvxpy_expression_problem_construction_seconds': 0.43513769999844953, 'decomposition_factorization_seconds': 0.060266600019531325, 'detailed_python_orchestration_seconds': 1678.9711437998776, 'detailed_unattributed_seconds': 0.0, 'input_validation_seconds': 0.0018050000217044726, 'per_rb_solve_search_seconds': 11.225247200010926, 'result_extraction_seconds': 0.0076196000300114974, 'tensor_matrix_preparation_seconds': 0.0009642999793868512, 'validation_audit_seconds': 0.0003034999972442165}, 'parent_seconds': 1690.7025177999603}, 'switching_service': {'accounted_fraction': 1.0, 'child_sum_seconds': 626.8926334999851, 'children': {'actual_hbf_validation_seconds': 0.03338979995169211, 'channel_rebuild_seconds': 7.7678809000208275, 'detailed_orchestration_seconds': 0.054247399981250055, 'detailed_stage2_seconds': 65.50066289998358, 'detailed_unattributed_seconds': 0.0, 'factorization_seconds': 0.05337340000551194, 'hbf_orchestration_seconds': 511.513008500071, 'movement_distance_time_energy_seconds': 0.00946220000332687, 'phase1_seconds': 39.267445099991164, 'queue_arrival_service_drop_seconds': 0.0006238999776542187, 'reduced_fd_seconds': 1.8638976000220282, 'reward_contribution_seconds': 0.008664199995109811, 'scheduling_seconds': 0.8069324999960372, 'stage1_seconds': 0.0, 'target_placement_application_seconds': 0.013045099985902198}, 'parent_seconds': 626.8926334999851}}`

## Interrupted Update 10

- Partial steps/hashes: `[36, 37]` / `['2b9c54aad1cd2aef1de63a36ad0e7f7dc0492bfe0d2393046bee66d9c636c992', '3c220079bbb6c7b95a8d1f28ef4a639f7c774c9ffc73d62e27106f89e0d06658']`.
- Partial rollout consumed: `False`; GAE attempted: `False`; critic/actor steps: `0/0`; checkpoint_010 saved: `False`.
- Restart and reuse are explicitly unauthorized.

## Tests

- Status: `COMPLETE`
- Collected/passed/failed/errors/skipped/xfailed/warnings: `606/602/0/0/4/0/3`.

## Limitations

- Only two additional four-transition updates persisted.
- The frozen panel contains four states.
- No convergence claim is made.
- No policy-improvement claim is made.
- No universal solver-stability claim is made.
- Update 11 was not attempted.
