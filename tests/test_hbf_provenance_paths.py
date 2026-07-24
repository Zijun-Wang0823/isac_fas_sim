from __future__ import annotations

import dataclasses
import json

import numpy as np

from core.types import ContinuousPlacementTopAction
from policies.continuous_top_policy import ContinuousPlacementLayer1Policy, ContinuousValueCritic
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    OnPolicyRolloutBuffer,
    load_continuous_stage1_config,
    save_continuous_checkpoint,
)
from train.stage1_common import make_stage1_env, make_stage1_scenario
from train.train_continuous_layer1 import canonical_reward_breakdown, hbf_interval_audit_rows


M4_MODE = "fixed_analog_full_covariance_sensing_first"
EXPECTED = {
    "effective_hbf_algorithm_hash": "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0",
    "hbf_algorithm_hash_schema": "mode_specific_v8",
}


def _mini_config():
    base = load_continuous_stage1_config()
    return dataclasses.replace(
        base,
        num_rb=2,
        num_users=1,
        num_objects=1,
        num_fa=2,
        num_active_ports_per_fa=2,
        num_active_ports=4,
        num_rf_chains=1,
        rb_frequencies=np.asarray([27.95e9, 28.05e9]),
        total_bandwidth=200.0e6,
        rb_bandwidth=100.0e6,
        fa_length_lambda=4.0,
        noise_power_comm=1.0e-9,
        noise_power_sensing=1.0e-9,
        traffic_arrival_lambda=600.0,
        initial_queue_bits=100_000.0,
        scientific_rate_min=10_000_000.0,
        g_max=1,
        u_max=1,
        num_scene_scatterers=0,
        comm_paths_per_link=1,
        sensing_paths_per_link=1,
        max_moved_fas_per_epoch=2,
        max_moved_active_ports_per_fa=2,
        reduced_fd_max_dimension=2,
        hbf_fas_per_cluster=2,
        hbf_rf_chains_per_cluster=1,
        hbf_num_rf_chains=1,
        hbf_elements_per_ttd=2,
    )


def test_actual_grouped_ttd_interval_and_checkpoint_share_current_identity(tmp_path):
    config = _mini_config()
    env = make_stage1_env(config, make_stage1_scenario(config, 20202), hbf_mode=M4_MODE)
    action = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros((config.num_fa, 2)),
        duration=2,
    )
    result = env.step_top(action)
    reward = canonical_reward_breakdown(env, result)
    rows = hbf_interval_audit_rows(
        env,
        result,
        reward,
        episode_index=0,
        slow_step_index=0,
        global_step=0,
    )
    for record, row in zip(env.last_fast_records, rows):
        audit = record["realized_gap"].hbf_result.audit
        assert {key: audit[key] for key in EXPECTED} == EXPECTED
        assert {
            "effective_hbf_algorithm_hash": row["M4_effective_hash"],
            "hbf_algorithm_hash_schema": row["hbf_algorithm_hash_schema"],
        } == EXPECTED

    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=7
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=8,
    )
    paths = save_continuous_checkpoint(
        tmp_path,
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        np.random.default_rng(9),
        env,
        OnPolicyRolloutBuffer(),
        completed_global_step=-1,
        next_global_step=0,
        current_episode_index=0,
        next_episode_index=0,
        current_slow_step_index=-1,
        next_slow_step_index=0,
        episode_complete=False,
        run_complete=False,
    )
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert {key: metadata[key] for key in EXPECTED} == EXPECTED
    assert {key: metadata["hbf_runtime_metadata"][key] for key in EXPECTED} == EXPECTED
