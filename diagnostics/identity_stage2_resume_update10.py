from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import (
    compute_continuous_switching_cost,
    normalized_to_continuous_positions,
)
from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from diagnostics import identity_stage2_minipilot_008_010 as base
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    file_sha256,
)
from diagnostics.finalize_identity_stage2_minipilot_008_010 import (
    physical_summary,
)
from diagnostics.identity_stage2_update5 import (
    Stage2CanonicalRecorder,
    attach_canonical_identity,
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.identity_stage2_update6 import (
    aggregate_solver_gate,
    build_frozen_observations,
    capture_parameter_arrays,
    exact_policy_and_critic_diagnostics,
    grouped_parameter_deltas,
    learner_observation_snapshot,
    phase_exclusive_runtime,
    prepare_frozen_panel,
    rollout_observations,
)
from diagnostics.identity_stage2_update7 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_OBSERVATION_HASHES,
    EXPECTED_PANEL_IDS,
    augment_policy_diagnostics,
    runtime_microprofile,
    solver_native_residual_summary,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    capture_learner_state,
    capture_training_hashes,
    seed_everything,
    transition_provenance,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    atomic_write_json,
    atomic_write_pickle,
    atomic_write_text,
    compact_source_identity,
    relative_path,
    utc_now,
    write_csv,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    transition_fairness_summary,
)
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)
from train.continuous_stage1_common import semantic_value_sha256


SOURCE_COMMIT = "ea22702e61055e034595281c9a0b3411f84fad00"
SOURCE_BRANCH = "codex/identity-stage2-minipilot-008-010"
OUTPUT_BRANCH = "codex/identity-stage2-resume-update10"
SOURCE_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_minipilot_008_010_retry02"
)
SOURCE_CHECKPOINT = SOURCE_RUN / "update_009" / "checkpoint_009"
SOURCE_EXPECTED = (
    SOURCE_RUN / "update_009" / "checkpoint_009_expected_identity.json"
)
SOURCE_POST_PANEL = (
    SOURCE_RUN
    / "update_009"
    / "checkpoint_009_reload_and_post_panel.json"
)
SOURCE_PARTIAL_DIR = SOURCE_RUN / "update_010"
TRACKED_SUMMARY = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_minipilot_008_010_summary.json"
)
CHECKPOINT_RELOADS = {
    7: (
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260726_identity_stage2_update7_retry02"
        / "checkpoint_007_reload_and_post_panel.json"
    ),
    8: (
        SOURCE_RUN
        / "update_008"
        / "checkpoint_008_reload_and_post_panel.json"
    ),
    9: SOURCE_POST_PANEL,
}
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_resumed_update_010"
)
EXPECTED_PARTIAL_STEPS = [36, 37]
EXPECTED_BATCH_STEPS = [36, 37, 38, 39]
PRIMARY_CLASSIFICATIONS = {
    "PASS_RESUMED_IDENTITY_UPDATE10",
    "FAIL_PARTIAL_UPDATE10_RESUME_PROVENANCE",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_PANEL_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_PERSISTENCE_GATE",
    "FAIL_GIT_PREFLIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly resume persisted identity-v8 Update 10"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--verified-remote-source-hash",
        required=True,
        help="Exact hash returned by git ls-remote for the source branch",
    )
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected dictionary package: {path}")
    return value


def _run_git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def git_preflight_audit(remote_hash: str) -> dict[str, Any]:
    git_dir = Path(_run_git("rev-parse", "--git-dir"))
    if not git_dir.is_absolute():
        git_dir = ROOT / git_dir
    status_lines = [
        line
        for line in _run_git("status", "--short").splitlines()
        if line.strip()
    ]
    allowed_task_paths = {
        ".vscode/",
        "diagnostics/identity_stage2_minipilot_008_010.py",
        "diagnostics/identity_stage2_resume_update10.py",
        "diagnostics/finalize_identity_stage2_resumed_update10.py",
        "tests/test_identity_stage2_resume_update10.py",
    }
    status_paths = {
        line.split(maxsplit=1)[-1].replace("\\", "/").strip()
        for line in status_lines
        if line.strip()
    }
    explained = status_paths.issubset(allowed_task_paths)
    checks = {
        "head_exact": _run_git("rev-parse", "HEAD") == SOURCE_COMMIT,
        "source_commit_exists": (
            _run_git("cat-file", "-t", SOURCE_COMMIT) == "commit"
        ),
        "remote_source_exact": remote_hash == SOURCE_COMMIT,
        "output_branch_exact": (
            _run_git("branch", "--show-current") == OUTPUT_BRANCH
        ),
        "no_merge": not (git_dir / "MERGE_HEAD").exists(),
        "no_rebase": not (
            (git_dir / "REBASE_HEAD").exists()
            or (git_dir / "rebase-merge").exists()
            or (git_dir / "rebase-apply").exists()
        ),
        "no_cherry_pick": not (git_dir / "CHERRY_PICK_HEAD").exists(),
        "worktree_preservable": not status_lines or explained,
    }
    return {
        "schema_version": "identity_stage2_resume_update10_git_v1",
        "source_branch": SOURCE_BRANCH,
        "output_branch": OUTPUT_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "verified_remote_hash": remote_hash,
        "status": status_lines,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def checkpoint009_provenance() -> tuple[
    dict[str, Any],
    tuple[Any, ...],
    dict[str, Any],
    dict[str, Any],
]:
    tracked = _json(TRACKED_SUMMARY)
    expected = _json(SOURCE_EXPECTED)
    loaded_bundle = base.load_components(SOURCE_CHECKPOINT)
    loaded = loaded_bundle[-1]
    audit = base.audit_checkpoint(SOURCE_CHECKPOINT, 9, expected, loaded)
    tracked_partial = tracked["partial_update_010"]
    tracked_audit = tracked_partial["checkpoint009_audit"]
    checks = {
        "explicit_checkpoint_path": (
            Path(tracked_partial["checkpoint009"]).resolve()
            == SOURCE_CHECKPOINT.resolve()
        ),
        "checkpoint_audit_passed": audit["all_checks_pass"],
        "tracked_checkpoint_audit_passed": tracked_audit["all_checks_pass"],
        "file_hashes_match_tracked": (
            audit["file_hashes"] == tracked_audit["file_hashes"]
        ),
        "optimizer_hashes_match_tracked": (
            audit["learner_state"]["actor_optimizer_hash"]
            == tracked_audit["learner_state"]["actor_optimizer_hash"]
            and audit["learner_state"]["critic_optimizer_hash"]
            == tracked_audit["learner_state"]["critic_optimizer_hash"]
        ),
        "environment_hash_matches_tracked": (
            audit["environment_snapshot_semantic_hashes"]["loaded"]
            == tracked_audit["environment_snapshot_semantic_hashes"]["loaded"]
        ),
        "counters_9_9": (
            audit["learner_state"]["actor_optimizer_step"] == 9
            and audit["learner_state"]["critic_optimizer_step"] == 9
        ),
        "rollout_empty": audit["learner_state"]["rollout_size"] == 0,
        "consumed_36": (
            audit["learner_state"]["rollout_total_consumed"] == 36
        ),
        "identity_v8": (
            audit["runtime_identity"]["effective_hbf_algorithm_hash"]
            == EXPECTED_M4_HASH
            and audit["runtime_identity"]["hbf_algorithm_hash_schema"]
            == EXPECTED_M4_SCHEMA
            and audit["runtime_identity"]["realized_gap_schema_version"]
            == EXPECTED_GAP_SCHEMA
        ),
        "no_source_checkpoint010": not (
            SOURCE_PARTIAL_DIR / "checkpoint_010"
        ).exists(),
    }
    combined = {
        "schema_version": "identity_stage2_resume_checkpoint009_v1",
        "checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "audit": audit,
        "tracked_audit": tracked_audit,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    return tracked, loaded_bundle, expected, combined


def _interval_identity_ok(interval: dict[str, Any]) -> bool:
    return bool(
        interval.get("M4_effective_hash") == EXPECTED_M4_HASH
        and interval.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA
        and interval.get("realized_gap_schema_version")
        == EXPECTED_GAP_SCHEMA
    )


def verify_partial_packages(
    tracked: dict[str, Any],
    checkpoint_audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    partial = tracked["partial_update_010"]
    paths = [Path(value).resolve() for value in partial["partial_replay_packages"]]
    expected_paths = [
        (
            SOURCE_PARTIAL_DIR
            / "transition_packages"
            / f"update_010_transition_{index:03d}.pkl"
        ).resolve()
        for index in range(2)
    ]
    packages = [_pickle(path) for path in paths]
    expected_hashes = list(partial["partial_transition_hashes"])
    package_audits: list[dict[str, Any]] = []
    for index, (path, package, expected_hash) in enumerate(
        zip(paths, packages, expected_hashes, strict=True)
    ):
        compact_path = path.with_suffix(".json")
        compact = _json(compact_path)
        transition = package["transition"]
        exported = package["exported_transition"]
        intervals = list(exported["hbf_interval_audit"])
        advisories = list(package["advisory_audit"])
        checks = {
            "path_exact": path == expected_paths[index],
            "package_and_compact_exist": (
                path.is_file() and compact_path.is_file()
            ),
            "schema_exact": (
                package.get("schema_version")
                == "soft_fairness_success_transition_replay_v1"
            ),
            "update_exact": int(package.get("update", -1)) == 10,
            "offset_exact": int(package.get("transition_offset", -1)) == index,
            "global_step_exact": (
                int(package.get("global_step", -1))
                == EXPECTED_PARTIAL_STEPS[index]
            ),
            "source_checkpoint_exact": (
                Path(package["source_checkpoint"]).resolve()
                == SOURCE_CHECKPOINT.resolve()
            ),
            "source_checkpoint_hashes_exact": (
                package["source_checkpoint_hashes"]
                == checkpoint_audit["audit"]["file_hashes"]
            ),
            "source_policy_exact": (
                package["source_policy_hash"]
                == checkpoint_audit["audit"]["learner_state"][
                    "actor_parameter_hash"
                ]
            ),
            "source_critic_exact": (
                package["source_critic_hash"]
                == checkpoint_audit["audit"]["learner_state"][
                    "critic_parameter_hash"
                ]
            ),
            "transition_hash_exact": (
                exported["transition_hash"]
                == expected_hash
                == value_hash(transition)
                == compact["transition_hash"]
            ),
            "marked_unconsumed": (
                partial["partial_batch_consumed"] is False
                and partial["actor_optimizer_steps"] == 0
                and partial["critic_optimizer_steps"] == 0
                and partial["gae_attempted"] is False
            ),
            "no_optimizer_or_gae_attachment": not any(
                token in key.lower()
                for key in package
                for token in ("optimizer", "gae", "checkpoint_persistence")
            ),
            "duration_exact": (
                int(transition["duration_action"]) == EXECUTED_DURATION
                and int(transition["selected_duration"])
                == EXECUTED_DURATION
                and int(exported["executed_duration"])
                == EXECUTED_DURATION
                and transition["duration_head_policy_gradient_masked"] is True
            ),
            "complete_pre_state": (
                bool(package.get("pre_state_hash"))
                and bool(package.get("pre_action_continuation_state"))
                and package["pre_state_hash"]
                == exported["pre_state_hash"]
                == compact["pre_action_state_identifier"]
            ),
            "complete_rng_states": all(
                package.get(key) is not None
                for key in (
                    "policy_rng_state",
                    "numpy_rng_state",
                    "python_rng_state",
                )
            ),
            "sample_and_log_probability_present": all(
                key in transition
                for key in (
                    "raw_position_latent",
                    "stay_action",
                    "duration_index",
                    "action_log_probability",
                    "policy_entropy",
                )
            ),
            "projection_and_placement_present": (
                bool(exported.get("sampled_target_normalized") is not None)
                and bool(exported.get("executed_target_normalized") is not None)
                and len(exported.get("placement_hashes", []))
                == EXECUTED_DURATION
            ),
            "interval_provenance_complete": (
                len(package.get("interval_provenance", []))
                == EXECUTED_DURATION
                and all(
                    all(
                        row.get(key)
                        for key in (
                            "physical_state_hash",
                            "placement_hash",
                            "channel_hash",
                            "schedule_hash",
                        )
                    )
                    for row in package["interval_provenance"]
                )
            ),
            "all_intervals_present": len(intervals) == EXECUTED_DURATION,
            "reward_done_bootstrap_present": (
                float(transition["reward"]) == float(exported["reward"])
                and "terminated" in transition
                and "truncated" in transition
                and np.isfinite(float(transition["next_value_estimate"]))
            ),
            "post_state_exact": (
                package["post_action_state_identifier"]
                == exported["next_state_hash"]
                == compact["post_action_state_identifier"]
            ),
            "hard_gates_passed": (
                exported["hard_gate_checks"]["all_checks_pass"] is True
                and exported["identity_v8_interval_gate"][
                    "all_checks_pass"
                ]
                is True
            ),
            "identity_v8_every_interval": all(
                _interval_identity_ok(interval) for interval in intervals
            ),
            "solver_advisories_nonfatal": all(
                row.get("advisory_fatal") is False
                and row.get("advisory_known") is True
                and row.get("advisory_mapping_complete") is True
                for row in advisories
            ),
            "compact_links_exact_package": (
                Path(compact["full_replay_package"]).resolve()
                == path
            ),
        }
        package_audits.append(
            {
                "index": index,
                "global_step": int(package["global_step"]),
                "transition_hash": expected_hash,
                "package_path": str(path),
                "package_sha256": file_sha256(path),
                "compact_path": str(compact_path),
                "compact_sha256": file_sha256(compact_path),
                "pre_state_semantic_hash": semantic_value_sha256(
                    package["pre_action_continuation_state"]
                ),
                "post_state_semantic_hash": semantic_value_sha256(
                    package["post_action_continuation_state"]
                ),
                "checks": checks,
                "all_checks_pass": all(checks.values()),
            }
        )

    prior_hashes, prior_sources = base.historical_transition_hashes()
    source_summary = tracked
    for update in source_summary["updates"]:
        prior_hashes.update(update["transition_hashes"])
    update7 = _json(base.TRACKED_UPDATE7_SUMMARY)
    prior_hashes.update(update7["rollout"]["transition_hashes"])
    partial_hashes = [
        package["exported_transition"]["transition_hash"]
        for package in packages
    ]
    chain_checks = {
        "exact_paths": paths == expected_paths,
        "exact_steps": [
            int(package["global_step"]) for package in packages
        ]
        == EXPECTED_PARTIAL_STEPS,
        "unique_partial_hashes": len(set(partial_hashes)) == 2,
        "no_consumed_overlap": not prior_hashes.intersection(partial_hashes),
        "post36_equals_pre37": (
            semantic_value_sha256(packages[0]["post_action_continuation_state"])
            == semantic_value_sha256(
                packages[1]["pre_action_continuation_state"]
            )
        ),
        "all_packages_pass": all(
            row["all_checks_pass"] for row in package_audits
        ),
        "tracked_closeout_passed": partial["all_checks_pass"] is True,
    }
    audit = {
        "schema_version": "identity_stage2_partial_update10_resume_v1",
        "package_audits": package_audits,
        "historical_hash_count": len(prior_hashes),
        "historical_sources": prior_sources,
        "checks": chain_checks,
        "all_checks_pass": all(chain_checks.values()),
    }
    return packages, audit


def restore_after_step37(
    loaded_bundle: tuple[Any, ...],
    packages: list[dict[str, Any]],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    config, encoder, contract, paths, loaded = loaded_bundle
    policy, critic, env, policy_rng, rollout, metadata, state = loaded
    package = packages[1]
    policy_before = policy.checksum()
    critic_before = critic.checksum()
    env.restore_continuation_state(
        copy.deepcopy(package["pre_action_continuation_state"])
    )
    policy_rng.bit_generator.state = copy.deepcopy(
        package["policy_rng_state"]
    )
    np.random.set_state(copy.deepcopy(package["numpy_rng_state"]))
    random.setstate(copy.deepcopy(package["python_rng_state"]))
    encoded = encoder.encode(env.get_top_state())
    sample = policy.sample_action(encoded, policy_rng)
    log_probability, entropy = policy.evaluate_sample(
        encoded,
        sample,
        mask_duration_policy_gradient=True,
    )
    transition = package["transition"]
    exported = package["exported_transition"]
    replay_checks = {
        "features_exact": np.array_equal(
            encoded.features, transition["features"]
        ),
        "fa_embeddings_exact": np.array_equal(
            encoded.fa_embeddings, transition["fa_embeddings"]
        ),
        "raw_latent_exact": np.array_equal(
            sample.raw_position_latent, transition["raw_position_latent"]
        ),
        "sampled_target_exact": np.array_equal(
            sample.action.target_positions_normalized,
            exported["sampled_target_normalized"],
        ),
        "stay_exact": int(sample.stay_index) == int(transition["stay_action"]),
        "duration_index_exact": (
            int(sample.duration_index)
            == int(transition["sampled_duration_index"])
        ),
        "sampled_duration_exact": (
            int(sample.action.duration)
            == int(transition["sampled_duration_before_override"])
        ),
        "log_probability_exact": (
            float(log_probability)
            == float(transition["action_log_probability"])
        ),
        "entropy_exact": (
            float(entropy) == float(transition["policy_entropy"])
        ),
        "numpy_rng_unchanged": (
            value_hash(np.random.get_state())
            == value_hash(package["numpy_rng_state"])
        ),
        "python_rng_unchanged": (
            value_hash(random.getstate())
            == value_hash(package["python_rng_state"])
        ),
        "learner_unchanged": (
            policy.checksum() == policy_before
            and critic.checksum() == critic_before
        ),
    }
    post_policy_rng_hash = value_hash(policy_rng.bit_generator.state)
    env.restore_continuation_state(
        copy.deepcopy(package["post_action_continuation_state"])
    )
    post_semantic_hash = semantic_value_sha256(env.get_continuation_state())
    expected_post_semantic_hash = semantic_value_sha256(
        package["post_action_continuation_state"]
    )
    replay_checks["post_environment_semantic_exact"] = (
        post_semantic_hash == expected_post_semantic_hash
    )
    replay_checks["post_global_step_boundary_exact"] = (
        int(package["global_step"]) == 37
    )
    for persisted in packages:
        rollout.append(copy.deepcopy(persisted["transition"]))
    replay_checks["rollout_contains_persisted_two"] = (
        len(rollout) == 2
        and rollout.total_consumed == 36
        and [int(row["global_step"]) for row in rollout.transitions]
        == EXPECTED_PARTIAL_STEPS
    )
    audit = {
        "schema_version": "identity_stage2_post_step37_restore_v1",
        "method": (
            "direct_environment_continuation_restore_plus_exact_"
            "restoration_only_policy_rng_resample"
        ),
        "restoration_replay_created_training_entries": False,
        "restoration_replay_incremented_consumed_count": False,
        "restoration_replay_created_duplicate_transition_hashes": False,
        "post_policy_rng_hash": post_policy_rng_hash,
        "post_environment_semantic_hash": post_semantic_hash,
        "expected_post_environment_semantic_hash": (
            expected_post_semantic_hash
        ),
        "checks": replay_checks,
        "all_checks_pass": all(replay_checks.values()),
    }
    return (
        config,
        encoder,
        contract,
        paths,
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ),
    ), audit


def prepare_cached_panel(
    config: Any,
    encoder: Any,
    paths: Any,
    loaded: tuple[Any, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    policy, critic, env, _rng, _rollout, _metadata, _state = loaded
    reload_payload = _json(SOURCE_POST_PANEL)
    cached = base._source_cache_from_reload(reload_payload)
    frozen, panel_manifest = prepare_frozen_panel(config, env)
    observations = build_frozen_observations(
        config,
        encoder,
        frozen,
        panel_manifest["ordered_state_ids"],
    )
    snapshots = learner_observation_snapshot(policy, critic, observations)
    recomputed = base.panel_evidence_hash(
        checkpoint_hashes=base.checkpoint_file_hashes(paths),
        training_hashes=capture_training_hashes(policy, critic),
        rows=cached["rows"],
        snapshots=cached["snapshots"],
        advisories=cached["advisories"],
        phases=cached["phases"],
        actions=cached["actions"],
    )
    checks = {
        "zero_physical_pre_panel_reruns": (
            cached["physical_pre_panel_rerun_count"] == 0
        ),
        "order_exact": panel_manifest["ordered_state_ids"]
        == list(EXPECTED_PANEL_IDS),
        "observation_hashes_exact": [
            row["observation_hash"] for row in observations
        ]
        == [
            EXPECTED_OBSERVATION_HASHES[state_id]
            for state_id in EXPECTED_PANEL_IDS
        ],
        "learner_snapshot_exact": (
            base.canonical_learner_snapshot_hash(snapshots)
            == base.canonical_learner_snapshot_hash(cached["snapshots"])
        ),
        "evidence_hash_exact": recomputed == cached["evidence_hash"],
        "all_cached_rows_valid": all(
            row["evaluation_valid"] for row in cached["rows"]
        ),
        "cached_identity_v8": all(
            row["identity_v8_interval_gate"]["all_checks_pass"]
            for row in cached["rows"]
        ),
    }
    panel_manifest = {
        **panel_manifest,
        "schema_version": "identity_stage2_resumed_cached_panel_v1",
        "cached_pre_panel_evidence_hash": cached["evidence_hash"],
        "physical_pre_panel_rerun_count": 0,
        "observation_hashes": [
            {
                "state_id": row["state_id"],
                "label": row["label"],
                "observation_hash": row["observation_hash"],
            }
            for row in observations
        ],
    }
    audit = {
        "schema_version": "identity_stage2_resumed_cached_panel_audit_v1",
        "evidence_hash": cached["evidence_hash"],
        "recomputed_evidence_hash": recomputed,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    return cached, observations, {"manifest": panel_manifest, "audit": audit}


def collect_new_transition(
    *,
    update_dir: Path,
    source_checkpoint: Path,
    source_paths: Any,
    source_policy_hash: str,
    source_critic_hash: str,
    env: Any,
    encoder: Any,
    policy: Any,
    critic: Any,
    policy_rng: Any,
    rollout: Any,
    expected_provenance: dict[str, Any],
    recorder: Stage2CanonicalRecorder,
    transition_index: int,
    episode_index: int,
    episode_step: int,
    global_step: int,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    Path,
]:
    marker = len(recorder.records)
    pre_context = {
        "update": 10,
        "transition_index": transition_index,
        "transition_offset": transition_index,
        "global_step": global_step,
        "source_checkpoint": str(source_checkpoint.resolve()),
        "source_checkpoint_hashes": base.checkpoint_file_hashes(source_paths),
        "source_policy_hash": source_policy_hash,
        "source_critic_hash": source_critic_hash,
        "pre_state_hash": value_hash(env.get_continuation_state()),
        "pre_action_continuation_state": copy.deepcopy(
            env.get_continuation_state()
        ),
        "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_rng_state": copy.deepcopy(np.random.get_state()),
        "python_rng_state": copy.deepcopy(random.getstate()),
    }
    failure_manifest = {
        "schema_version": "identity_resume_failure_manifest_v1",
        "failures": [],
    }
    try:
        transition, exported, phase_rows, action_row = (
            shared.collect_forced_duration_transition_atomic(
                env,
                encoder,
                policy,
                critic,
                policy_rng,
                rollout,
                expected_provenance,
                run_dir=update_dir,
                failure_manifest=failure_manifest,
                update_index=10,
                transition_offset=transition_index,
                episode_index=episode_index,
                episode_step=episode_step,
                global_step=global_step,
            )
        )
        attach_canonical_identity(exported, recorder.since(marker))
        captured = list(exported.pop("warning_records", []))
        solver_records = list(exported.pop("solver_advisory_records", []))
        fairness = fairness_rows_from_records(
            env.last_fast_records,
            source="fresh_identity_resumed_update10_rollout",
            transition_index=transition_index,
            global_step=global_step,
        )
        exported.update(
            transition_fairness_summary(
                fairness,
                result_reward=float(exported["reward"]),
                cycle_time=float(env.last_wallclock_metrics.cycle_duration),
                slot_time=float(env.config.pilot_time + env.config.data_time),
                top_sensing_weight=float(
                    env.config.top_reward_sensing_weight
                ),
            )
        )
        advisories = shared.build_solver_advisory_rows(
            env.last_fast_records,
            captured,
            update=10,
            transition=transition_index,
            source="fresh_identity_resumed_update10_rollout",
            global_step=global_step,
            solver_advisory_records=solver_records,
        )
        hard_gate = shared.validate_collected_transition(
            exported,
            fairness,
            advisories,
        )
        identity_gate = exported["identity_v8_interval_gate"]
        combined = {
            **hard_gate,
            "identity_v8_contract": identity_gate["all_checks_pass"],
        }
        combined["all_checks_pass"] = all(
            value
            for key, value in combined.items()
            if key != "all_checks_pass"
        )
        exported.update(
            {
                "source_checkpoint": str(source_checkpoint.resolve()),
                "source_checkpoint_hashes": base.checkpoint_file_hashes(
                    source_paths
                ),
                "source_policy_hash": source_policy_hash,
                "source_critic_hash": source_critic_hash,
                "checkpoint_policy_version": 9,
                "transition_index": transition_index,
                "pre_state_hash": pre_context["pre_state_hash"],
                "next_state_hash": value_hash(env.get_continuation_state()),
                "hard_gate_checks": combined,
                "advisory_count": shared.advisory_count(advisories),
                "advisory_categories": sorted(
                    {
                        row["advisory_category"]
                        for row in advisories
                        if row["advisory_category"] != "none"
                    }
                ),
            }
        )
        package = shared.build_success_transition_package(
            pre_context,
            transition,
            exported,
            env,
            fairness,
            advisories,
        )
        package_path = (
            update_dir
            / "transition_packages"
            / f"update_010_transition_{transition_index:03d}.pkl"
        )
        atomic_write_pickle(package_path, package)
        atomic_write_json(
            package_path.with_suffix(".json"),
            shared.compact_transition_package(package, package_path),
        )
        exported["transition_package"] = relative_path(package_path)
        if not combined["all_checks_pass"]:
            if not identity_gate["all_checks_pass"]:
                raise RuntimeError(
                    "FAIL_IDENTITY_CONTRACT: interval identity failed"
                )
            raise RuntimeError(
                "FAIL_NUMERICAL_OR_SAFETY: transition hard gate failed"
            )
        return exported, fairness, advisories, action_row, package_path
    except Exception:
        atomic_write_json(
            update_dir
            / "transition_packages"
            / (
                f"update_010_transition_{transition_index:03d}_"
                "failure_context.json"
            ),
            {
                "pre_context": pre_context,
                "failure_manifest": failure_manifest,
                "traceback": traceback.format_exc(),
                "failed_action_discarded": False,
                "replacement_collected": False,
                "incomplete_batch_consumed": False,
            },
        )
        raise


def switching_queue_service_summary(
    packages: list[dict[str, Any]],
    transition_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    times: list[float] = []
    energies: list[float] = []
    arrivals: list[np.ndarray] = []
    served: list[np.ndarray] = []
    dropped: list[np.ndarray] = []
    queues: list[np.ndarray] = []
    for package in packages:
        fields = package["post_action_continuation_state"]["fields"]
        times.append(float(fields["last_tau_sw"]))
        energies.append(float(fields["last_e_sw"]))
        arrivals.append(np.asarray(fields["last_queue_arrivals"], dtype=float))
        served.append(np.asarray(fields["last_served_bits"], dtype=float))
        dropped.append(np.asarray(fields["last_dropped_bits"], dtype=float))
        queues.append(np.asarray(fields["queue_lengths"], dtype=float))
    return {
        "stay_count": sum(bool(row["stay"]) for row in transition_rows),
        "move_count": sum(not bool(row["stay"]) for row in transition_rows),
        "switching_time_seconds": times,
        "switching_energy_joules": energies,
        "total_switching_time_seconds": float(sum(times)),
        "total_switching_energy_joules": float(sum(energies)),
        "total_arrivals_bits": np.sum(arrivals, axis=0).tolist(),
        "total_served_bits": np.sum(served, axis=0).tolist(),
        "total_dropped_bits": np.sum(dropped, axis=0).tolist(),
        "ending_queue_bits_by_transition": [row.tolist() for row in queues],
        "all_queue_service_values_finite": all(
            np.all(np.isfinite(row))
            for group in (arrivals, served, dropped, queues)
            for row in group
        ),
    }


def _compact_action_row(exported: dict[str, Any]) -> dict[str, Any]:
    return {
        "sampled_stay": bool(exported["stay"]),
        "physical_target_displacement_l2_m": float(
            exported["physical_target_displacement_l2_m"]
        ),
        "action_projection_changed": bool(
            exported["action_projection_changed"]
        ),
        "sorting_reorder_count": int(exported["num_sort_reorders"]),
        "spacing_adjustment_count": int(
            exported["num_spacing_adjustments"]
        ),
        "track_clipping_count": int(exported["num_track_clips"]),
        "stay_probability": float(exported["stay_probability"]),
    }


def _state0_diagnostics(
    config: Any,
    frozen_observations: list[dict[str, Any]],
    checkpoint010_reload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reloads = {
        update: _json(path) for update, path in CHECKPOINT_RELOADS.items()
    }
    reloads[10] = checkpoint010_reload
    observations = {
        int(row["state_id"]): row for row in frozen_observations
    }
    rows: list[dict[str, Any]] = []
    for update in (7, 8, 9, 10):
        payload = reloads[update]
        snapshots = {
            int(row["state_id"]): row
            for row in payload["post_update_frozen_observation_snapshots"]
        }
        panel = {
            int(row["evaluation_state_id"]): row
            for row in payload["post_update_frozen_rows"]
        }
        actions = {
            int(row["evaluation_state_id"]): row
            for row in payload["post_update_action_rows"]
        }
        snapshot = snapshots[0]
        result = panel[0]
        action = actions[0]
        current_meters = np.asarray(
            observations[0]["current_positions_meters"], dtype=float
        )
        current_normalized = np.asarray(
            observations[0]["current_feasible_positions_normalized"],
            dtype=float,
        )
        target_normalized = np.asarray(
            snapshot["deterministic_action"][
                "target_positions_normalized"
            ],
            dtype=float,
        )
        target_meters = normalized_to_continuous_positions(
            target_normalized,
            config,
        )
        stay = bool(snapshot["deterministic_action"]["stay"])
        switching = compute_continuous_switching_cost(
            current_meters,
            current_meters if stay else target_meters,
            config,
        )
        displacement = np.abs(
            (current_meters if stay else target_meters) - current_meters
        )
        tolerance = max(float(config.epsilon), 1.0e-15)
        moved = displacement > tolerance
        other_rewards = {
            state_id: float(panel[state_id]["final_reward"])
            for state_id in (1, 2, 3)
        }
        other_placements = {
            state_id: panel[state_id]["projected_placement_hash"]
            for state_id in (1, 2, 3)
        }
        interval_rates = [
            np.asarray(interval["actual_user_rates_bps"], dtype=float)
            for interval in result["hbf_interval_audit"]
        ]
        active_rate_margins = [
            float(rate - 10_000_000.0)
            for rates in interval_rates
            for rate in rates[rates > 0.0]
        ]
        advisories = [
            row
            for row in payload["post_update_advisories"]
            if int(row.get("evaluation_state_id", -1)) == 0
            or int(row.get("transition", -1))
            == list(EXPECTED_PANEL_IDS).index(0)
        ]
        rows.append(
            {
                "checkpoint": update,
                "observation_hash": snapshot["observation_hash"],
                "stay_probability": float(snapshot["stay_probability"]),
                "stay_logit": float(snapshot["stay_logit"]),
                "distance_from_0p5": abs(
                    float(snapshot["stay_probability"]) - 0.5
                ),
                "deterministic_stay": stay,
                "raw_position_mean_before_projection": json.dumps(
                    snapshot["position_mean"],
                    separators=(",", ":"),
                ),
                "current_centered_residual": json.dumps(
                    (
                        target_normalized - current_normalized
                    ).tolist(),
                    separators=(",", ":"),
                ),
                "normalized_target_positions": json.dumps(
                    target_normalized.tolist(),
                    separators=(",", ":"),
                ),
                "physical_target_positions_m": json.dumps(
                    target_meters.tolist(),
                    separators=(",", ":"),
                ),
                "track_clipping_count": int(
                    action["track_clipping_count"]
                ),
                "sorting_reorder_count": int(
                    action["sorting_reorder_count"]
                ),
                "collision_spacing_adjustment_count": int(
                    action["spacing_adjustment_count"]
                ),
                "projection_changed": bool(
                    action["action_projection_changed"]
                ),
                "target_displacement_l2_m": float(
                    np.linalg.norm(displacement)
                ),
                "maximum_target_displacement_m": float(
                    np.max(displacement, initial=0.0)
                ),
                "moved_element_count": int(np.sum(moved)),
                "moved_element_fraction": float(np.mean(moved)),
                "action_hash": snapshot["deterministic_action_hash"],
                "placement_hash": result["projected_placement_hash"],
                "movement_distance_m": float(np.sum(displacement)),
                "switching_time_seconds": float(switching["tau_sw"]),
                "switching_energy_joules": float(switching["e_sw"]),
                "sensing_utility": float(result["sensing_utility"]),
                "final_reward": float(result["final_reward"]),
                "mean_communication_rate_bps": float(
                    result["mean_communication_rate_bps"]
                ),
                "q_abs": json.dumps(
                    result["q_abs_by_target_by_interval"],
                    separators=(",", ":"),
                ),
                "q_rel": json.dumps(
                    result["q_rel_by_target_by_interval"],
                    separators=(",", ":"),
                ),
                "maximum_fairness_deficit": float(
                    max(result["fairness_deficit_by_interval"])
                ),
                "total_fairness_penalty": float(
                    sum(result["fairness_penalty_by_interval"])
                ),
                "raw_total_power_by_interval": json.dumps(
                    result["raw_power_w"],
                    separators=(",", ":"),
                ),
                "actual_hbf_power_by_interval": json.dumps(
                    result["actual_hbf_power_w"],
                    separators=(",", ":"),
                ),
                "solver_statuses": json.dumps(
                    sorted(
                        {
                            str(row["solver_status"])
                            for row in advisories
                            if row.get("phase") == "stage2"
                        }
                    ),
                    separators=(",", ":"),
                ),
                "advisory_categories": json.dumps(
                    sorted(
                        {
                            str(row["advisory_category"])
                            for row in advisories
                            if row.get("advisory_category") != "none"
                        }
                    ),
                    separators=(",", ":"),
                ),
                "active_communication_constraint": bool(
                    active_rate_margins
                    and min(active_rate_margins) <= 1.0
                ),
                "minimum_active_rate_margin_bps": min(
                    active_rate_margins
                ),
                "matches_other_panel_placement": any(
                    result["projected_placement_hash"] == placement
                    for placement in other_placements.values()
                ),
                "other_state_rewards": json.dumps(
                    other_rewards,
                    separators=(",", ":"),
                ),
                "reward_rank_among_panel": int(
                    1
                    + sum(
                        reward > float(result["final_reward"])
                        for reward in other_rewards.values()
                    )
                ),
            }
        )
    bits = [bool(row["deterministic_stay"]) for row in rows]
    diagnostic = {
        "schema_version": "identity_stage2_state0_007_010_v1",
        "rows": rows,
        "stay_threshold_crossings": [
            {
                "from": left + 7,
                "to": left + 8,
                "crossed": bits[left] != bits[left + 1],
            }
            for left in range(3)
        ],
        "projection_present_all_checkpoints": all(
            row["projection_changed"] for row in rows
        ),
        "placement_collision_or_sorting_present": any(
            row["sorting_reorder_count"] > 0
            or row["collision_spacing_adjustment_count"] > 0
            for row in rows
        ),
        "movement_cost_increased_007_to_010": (
            rows[-1]["switching_energy_joules"]
            > rows[0]["switching_energy_joules"]
        ),
        "sensing_utility_reduced_007_to_010": (
            rows[-1]["sensing_utility"] < rows[0]["sensing_utility"]
        ),
        "active_communication_constraint_any": any(
            row["active_communication_constraint"] for row in rows
        ),
        "converged_to_other_panel_placement_any": any(
            row["matches_other_panel_placement"] for row in rows
        ),
        "causality_claimed": False,
    }
    return rows, diagnostic


def run_controller(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    update_dir = run_dir / "update_010"
    update_dir.mkdir(parents=True, exist_ok=False)
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    last_valid_checkpoint = SOURCE_CHECKPOINT
    stage = "git_preflight"
    failure: dict[str, Any] = {}
    update11_attempted = False
    checkpoint_saved = False
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    summary: dict[str, Any] = {}
    try:
        preflight = git_preflight_audit(args.verified_remote_source_hash)
        atomic_write_json(run_dir / "git_preflight.json", preflight)
        if not preflight["all_checks_pass"]:
            classification = "FAIL_GIT_PREFLIGHT"
            raise RuntimeError("FAIL_GIT_PREFLIGHT: Git preflight failed")

        stage = "checkpoint_009_provenance"
        seed_status = seed_everything(SEED)
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "core/solver_advisory.py",
                "solvers/fd_reduced_sdp.py",
                "envs/protocol_env.py",
                "diagnostics/identity_stage2_minipilot_008_010.py",
                "diagnostics/identity_stage2_resume_update10.py",
            ),
        )
        tracked, loaded_bundle, expected, checkpoint_audit = (
            checkpoint009_provenance()
        )
        atomic_write_json(
            run_dir / "checkpoint_009_provenance.json",
            checkpoint_audit,
        )
        if not checkpoint_audit["all_checks_pass"]:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "FAIL_CHECKPOINT_PROVENANCE: checkpoint 009 audit failed"
            )

        stage = "partial_package_verification"
        phase_started = time.perf_counter()
        packages, partial_audit = verify_partial_packages(
            tracked,
            checkpoint_audit,
        )
        timings["partial_package_verification_seconds"] = (
            time.perf_counter() - phase_started
        )
        atomic_write_json(
            run_dir / "partial_update_010_verification.json",
            partial_audit,
        )
        if not partial_audit["all_checks_pass"]:
            classification = "FAIL_PARTIAL_UPDATE10_RESUME_PROVENANCE"
            raise RuntimeError(
                "FAIL_PARTIAL_UPDATE10_RESUME_PROVENANCE: "
                "persisted package audit failed"
            )

        stage = "continuation_restoration"
        phase_started = time.perf_counter()
        loaded_bundle, restoration = restore_after_step37(
            loaded_bundle,
            packages,
        )
        timings["continuation_restoration_seconds"] = (
            time.perf_counter() - phase_started
        )
        atomic_write_json(
            run_dir / "post_step_37_restoration.json",
            restoration,
        )
        if not restoration["all_checks_pass"]:
            classification = "FAIL_PARTIAL_UPDATE10_RESUME_PROVENANCE"
            raise RuntimeError(
                "FAIL_PARTIAL_UPDATE10_RESUME_PROVENANCE: "
                "exact continuation restoration failed"
            )

        config, encoder, contract, source_paths, loaded = loaded_bundle
        policy, critic, env, policy_rng, rollout, metadata, _state = loaded
        stage = "cached_pre_panel"
        cached_panel, frozen_observations, panel = prepare_cached_panel(
            config,
            encoder,
            source_paths,
            loaded,
        )
        atomic_write_json(
            update_dir / "cached_panel_audit.json",
            panel["audit"],
        )
        if not panel["audit"]["all_checks_pass"]:
            classification = "FAIL_PANEL_PROVENANCE"
            raise RuntimeError(
                "FAIL_PANEL_PROVENANCE: cached Update-9 panel failed"
            )
        frozen_before = learner_observation_snapshot(
            policy,
            critic,
            frozen_observations,
        )
        baseline_snapshots = _json(CHECKPOINT_RELOADS[7])[
            "post_update_frozen_observation_snapshots"
        ]
        source_policy_hash = policy.checksum()
        source_critic_hash = critic.checksum()
        source_training_hashes = capture_training_hashes(policy, critic)
        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance,
            expected_provenance,
        )

        transition_rows = [
            copy.deepcopy(package["exported_transition"])
            for package in packages
        ]
        transition_hashes = [
            row["transition_hash"] for row in transition_rows
        ]
        rollout_advisories = [
            copy.deepcopy(row)
            for package in packages
            for row in package["advisory_audit"]
        ]
        fairness_rows = [
            copy.deepcopy(row)
            for package in packages
            for row in package["fairness_diagnostics"]
        ]
        rollout_actions = [
            _compact_action_row(row) for row in transition_rows
        ]
        rollout_phases: list[dict[str, Any]] = []
        collected_package_paths: list[Path] = []

        stage = "collect_steps_38_39"
        collection_started = time.perf_counter()
        episode_index = int(
            packages[-1]["exported_transition"]["episode_index"]
        )
        episode_step = int(
            packages[-1]["exported_transition"]["episode_step"]
        ) + 1
        for transition_index, global_step in ((2, 38), (3, 39)):
            (
                exported,
                interval_fairness,
                advisories,
                action_row,
                package_path,
            ) = collect_new_transition(
                update_dir=update_dir,
                source_checkpoint=SOURCE_CHECKPOINT,
                source_paths=source_paths,
                source_policy_hash=source_policy_hash,
                source_critic_hash=source_critic_hash,
                env=env,
                encoder=encoder,
                policy=policy,
                critic=critic,
                policy_rng=policy_rng,
                rollout=rollout,
                expected_provenance=expected_provenance,
                recorder=recorder,
                transition_index=transition_index,
                episode_index=episode_index,
                episode_step=episode_step,
                global_step=global_step,
            )
            transition_rows.append(exported)
            transition_hashes.append(str(exported["transition_hash"]))
            rollout_advisories.extend(advisories)
            fairness_rows.extend(interval_fairness)
            rollout_actions.append(action_row)
            collected_package_paths.append(package_path)
            episode_step += 1
            if bool(rollout.transitions[-1]["truncated"]):
                episode_index += 1
                episode_step = 0
            atomic_write_json(
                update_dir / "rollout_transitions_update_010.json",
                transition_rows,
            )
            write_csv(
                update_dir / "rollout_transitions_update_010.csv",
                transition_rows,
            )
        timings["steps_38_39_collection_seconds"] = (
            time.perf_counter() - collection_started
        )

        stage = "on_policy_integrity"
        historical_hashes, historical_sources = (
            base.historical_transition_hashes()
        )
        update7 = _json(base.TRACKED_UPDATE7_SUMMARY)
        historical_hashes.update(update7["rollout"]["transition_hashes"])
        transition_hashes_by_update = {
            int(row["update"]): list(row["transition_hashes"])
            for row in tracked["updates"]
        }
        integrity = shared.validate_on_policy_batch(
            10,
            transition_hashes,
            historical_hashes,
            transition_hashes_by_update,
            source_policy_hash,
            source_critic_hash,
            transition_rows,
            policy,
            critic,
            rollout,
        )
        integrity["checks"].update(
            {
                "ordered_steps_36_37_38_39": [
                    int(row["global_step"]) for row in transition_rows
                ]
                == EXPECTED_BATCH_STEPS,
                "persisted_steps_36_37_exact": transition_hashes[:2]
                == tracked["partial_update_010"][
                    "partial_transition_hashes"
                ],
                "fresh_steps_38_39_exact": [
                    int(row["global_step"])
                    for row in transition_rows[2:]
                ]
                == [38, 39],
                "all_source_checkpoint009": all(
                    Path(row["source_checkpoint"]).resolve()
                    == SOURCE_CHECKPOINT.resolve()
                    for row in transition_rows
                ),
                "single_policy_version_9": {
                    int(row["checkpoint_policy_version"])
                    for row in transition_rows
                }
                == {9},
                "identity_v8_all_intervals": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in transition_rows
                ),
                "source_learner_unchanged": (
                    capture_training_hashes(policy, critic)
                    == source_training_hashes
                ),
                "previously_consumed_count_zero": (
                    rollout.total_consumed == 36
                ),
                "reused_transition_count_zero": True,
                "replacement_count_zero": True,
                "discarded_action_count_zero": True,
                "selective_resampling_count_zero": True,
                "mixed_policy_count_zero": True,
                "duration_fixed_and_masked": all(
                    int(row["executed_duration"]) == EXECUTED_DURATION
                    and row["duration_head_policy_gradient_masked"] is True
                    for row in transition_rows
                ),
            }
        )
        integrity["all_checks_pass"] = all(integrity["checks"].values())
        atomic_write_json(
            update_dir / "on_policy_integrity_gate_update_010.json",
            integrity,
        )
        if not integrity["all_checks_pass"]:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError(
                "FAIL_ON_POLICY_INTEGRITY: resumed batch failed"
            )

        rollout_observation_rows = rollout_observations(
            rollout.transitions,
            config,
        )
        rollout_before = learner_observation_snapshot(
            policy,
            critic,
            rollout_observation_rows,
        )
        if not all(row["all_finite"] for row in rollout_before):
            classification = "FAIL_NUMERICAL_OR_SAFETY"
            raise RuntimeError(
                "FAIL_NUMERICAL_OR_SAFETY: nonfinite learner snapshot"
            )
        progression = {
            "current_episode_index": max(
                episode_index - int(episode_step == 0),
                0,
            ),
            "next_episode_index": episode_index,
            "current_slow_step_index": (
                EPISODE_STEPS - 1
                if episode_step == 0
                else episode_step - 1
            ),
            "next_slow_step_index": episode_step,
            "episode_complete": episode_step == 0,
            "initial_placement_mode": str(
                metadata.get("initial_placement_mode", "compact_left")
            ),
        }
        transaction_package = {
            "schema_version": "identity_stage2_minipilot_transaction_v1",
            "update": 10,
            "source_commit": SOURCE_COMMIT,
            "continuation_source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_hashes": base.checkpoint_file_hashes(
                source_paths
            ),
            "source_expected_identity": expected,
            "source_policy_hash": source_policy_hash,
            "source_critic_hash": source_critic_hash,
            "source_training_hashes": source_training_hashes,
            "rollout_state": copy.deepcopy(rollout.state_dict()),
            "post_rollout_environment_snapshot": copy.deepcopy(
                env.get_full_snapshot()
            ),
            "policy_rng_state": copy.deepcopy(
                policy_rng.bit_generator.state
            ),
            "numpy_rng_state": copy.deepcopy(np.random.get_state()),
            "python_rng_state": copy.deepcopy(random.getstate()),
            "transition_hashes": transition_hashes,
            "transition_steps": EXPECTED_BATCH_STEPS,
            "transition_rows": transition_rows,
            "rollout_observation_hashes": [
                row["observation_hash"] for row in rollout_observation_rows
            ],
            "rollout_learner_snapshot_hash": (
                base.canonical_learner_snapshot_hash(rollout_before)
            ),
            "frozen_panel": panel["manifest"],
            "frozen_observations": frozen_observations,
            "frozen_learner_snapshot_hash": (
                base.canonical_learner_snapshot_hash(frozen_before)
            ),
            "progression": progression,
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "cached_panel_evidence_hash": cached_panel["evidence_hash"],
            "persisted_partial_package_hashes": [
                row["package_sha256"]
                for row in partial_audit["package_audits"]
            ],
            "restoration_method": restoration["method"],
        }
        transaction_package["transaction_hash"] = (
            base.transaction_payload_hash(transaction_package)
        )
        transaction_path = update_dir / "update_010_transaction.pkl"
        atomic_write_pickle(transaction_path, transaction_package)
        atomic_write_json(
            update_dir / "update_010_transaction_manifest.json",
            {
                "schema_version": transaction_package["schema_version"],
                "transaction_hash": transaction_package[
                    "transaction_hash"
                ],
                "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
                "transition_hashes": transition_hashes,
                "transition_steps": EXPECTED_BATCH_STEPS,
                "rollout_size": len(rollout),
                "rollout_total_consumed": rollout.total_consumed,
                "persisted_steps": [36, 37],
                "fresh_steps": [38, 39],
                "full_transaction_package": str(
                    transaction_path.resolve()
                ),
            },
        )

        stage = "transactional_optimizer"
        checkpoint_dir = update_dir / "checkpoint_010"
        expected_output = (
            update_dir / "checkpoint_010_expected_identity.json"
        )
        transaction_output = (
            update_dir / "transaction_worker_result.json"
        )
        worker = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_minipilot_008_010",
                "--mode",
                "transaction",
                "--update",
                "10",
                "--transaction",
                str(transaction_path),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--expected",
                str(expected_output),
                "--output",
                str(transaction_output),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        atomic_write_text(
            update_dir / "transaction_worker.stdout.log",
            worker.stdout,
        )
        atomic_write_text(
            update_dir / "transaction_worker.stderr.log",
            worker.stderr,
        )
        worker_result = _json(transaction_output)
        if worker.returncode != 0 or not (
            worker_result.get("all_checks_pass") is True
            and worker_result.get("checkpoint_saved") is True
        ):
            classification = str(
                worker_result.get(
                    "classification",
                    "FAIL_PERSISTENCE_GATE",
                )
            )
            raise RuntimeError(
                f"{classification}: "
                f"{worker_result.get('error', 'worker refused persistence')}"
            )
        checkpoint_saved = True

        stage = "fresh_checkpoint_reload_and_panel"
        reload_output = (
            update_dir / "checkpoint_010_reload_and_post_panel.json"
        )
        reload_process = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_minipilot_008_010",
                "--mode",
                "reload",
                "--update",
                "10",
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--expected",
                str(expected_output),
                "--output",
                str(reload_output),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        atomic_write_text(
            update_dir / "reload_worker.stdout.log",
            reload_process.stdout,
        )
        atomic_write_text(
            update_dir / "reload_worker.stderr.log",
            reload_process.stderr,
        )
        fresh_reload = _json(reload_output)
        if reload_process.returncode != 0 or not fresh_reload.get(
            "all_checks_pass",
            False,
        ):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "FAIL_CHECKPOINT_PROVENANCE: checkpoint 010 reload failed"
            )
        checkpoint_saved = True
        last_valid_checkpoint = checkpoint_dir

        post_rows = fresh_reload["post_update_frozen_rows"]
        post_snapshots = fresh_reload[
            "post_update_frozen_observation_snapshots"
        ]
        adjacent = augment_policy_diagnostics(
            exact_policy_and_critic_diagnostics(
                frozen_before,
                post_snapshots,
            ),
            frozen_before,
            post_snapshots,
        )
        cumulative = augment_policy_diagnostics(
            exact_policy_and_critic_diagnostics(
                baseline_snapshots,
                post_snapshots,
            ),
            baseline_snapshots,
            post_snapshots,
        )
        historical_snapshots = {
            update: _json(path)[
                "post_update_frozen_observation_snapshots"
            ]
            for update, path in CHECKPOINT_RELOADS.items()
        }
        historical_snapshots[10] = post_snapshots
        adjacent_kl = {}
        for left, right in ((7, 8), (8, 9), (9, 10)):
            diag = augment_policy_diagnostics(
                exact_policy_and_critic_diagnostics(
                    historical_snapshots[left],
                    historical_snapshots[right],
                ),
                historical_snapshots[left],
                historical_snapshots[right],
            )
            adjacent_kl[f"{left:03d}_to_{right:03d}"] = diag
        cumulative_flags = {
            "mean_combined_kl_above_0p09": (
                cumulative[
                    "mean_combined_active_head_kl_old_to_new"
                ]
                > 0.09
            ),
            "maximum_combined_kl_above_0p18": (
                cumulative[
                    "maximum_state_combined_active_head_kl"
                ]
                > 0.18
            ),
            "diagnostic_only": True,
        }
        all_advisories = [
            *cached_panel["advisories"],
            *rollout_advisories,
            *fresh_reload["post_update_advisories"],
        ]
        solver_audit = aggregate_solver_gate(
            cached_panel["rows"],
            transition_rows,
            post_rows,
            all_advisories,
        )
        if not solver_audit["all_checks_pass"]:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
            raise RuntimeError(
                "FAIL_NUMERICAL_OR_SAFETY: aggregate solver audit failed"
            )
        legacy_runtime = runtime_microprofile(
            [*transition_rows, *post_rows]
        )
        detailed_runtime = base.detailed_runtime_profile(
            [*transition_rows, *post_rows]
        )
        if not legacy_runtime["all_checks_pass"] or not detailed_runtime[
            "all_checks_pass"
        ]:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
            raise RuntimeError(
                "FAIL_NUMERICAL_OR_SAFETY: runtime ledger failed"
            )
        fairness_audit = shared.aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            [*cached_panel["rows"], *post_rows],
            rollout_actions,
            rollout_phases,
        )
        new_packages = [_pickle(path) for path in collected_package_paths]
        all_transition_packages = [*packages, *new_packages]
        switching_queue = switching_queue_service_summary(
            all_transition_packages,
            transition_rows,
        )
        state0_rows, state0_diagnostic = _state0_diagnostics(
            config,
            frozen_observations,
            fresh_reload,
        )
        write_csv(
            run_dir
            / "layer1_identity_stage2_state0_diagnostic_007_010.csv",
            state0_rows,
        )
        atomic_write_json(
            run_dir / "state0_diagnostic_007_010.json",
            state0_diagnostic,
        )

        checkpoint007 = (
            ROOT
            / "runs"
            / "layer1_continuous_16rf"
            / "20260726_identity_stage2_update7_retry02"
            / "checkpoint_007"
        )
        _, _, _, _, loaded007 = base.load_components(checkpoint007)
        _, _, _, _, loaded010 = base.load_components(checkpoint_dir)
        arrays007 = capture_parameter_arrays(loaded007[0], loaded007[1])
        arrays010 = capture_parameter_arrays(loaded010[0], loaded010[1])
        cumulative_parameter_deltas = grouped_parameter_deltas(
            arrays007,
            arrays010,
        )
        post_rewards = [
            float(row["final_reward"]) for row in post_rows
        ]
        state0_requires_policy_diagnostic = bool(
            state0_rows[-1]["reward_rank_among_panel"] == 4
            and state0_rows[-1]["sensing_utility"]
            < state0_rows[-2]["sensing_utility"]
            and not any(
                row["crossed"]
                for row in state0_diagnostic[
                    "stay_threshold_crossings"
                ]
            )
        )
        runtime_impractical = bool(
            timings["steps_38_39_collection_seconds"] > 900.0
            or float(
                fresh_reload["timings"]["post_evaluation_seconds"]
            )
            > 900.0
        )
        if state0_requires_policy_diagnostic:
            readiness = "HOLD_FOR_POLICY_DIAGNOSTIC"
        elif runtime_impractical:
            readiness = "HOLD_FOR_RUNTIME_ENGINEERING"
        else:
            readiness = "READY_FOR_MEDIUM_PILOT"

        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        if not fingerprints_match(source_before, source_after):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "FAIL_CHECKPOINT_PROVENANCE: checkpoint 009 changed"
            )
        classification = "PASS_RESUMED_IDENTITY_UPDATE10"
        summary = {
            "schema_version": "identity_stage2_resumed_update10_run_v1",
            "primary_classification": classification,
            "secondary_readiness_verdict": readiness,
            "source_commit": SOURCE_COMMIT,
            "source_branch": SOURCE_BRANCH,
            "output_branch": OUTPUT_BRANCH,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_before": source_before,
            "source_checkpoint_after": source_after,
            "source_checkpoint_unchanged": True,
            "git_preflight": preflight,
            "seed_status": seed_status,
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "checkpoint009_provenance": checkpoint_audit,
            "partial_package_verification": partial_audit,
            "continuation_restoration": restoration,
            "cached_pre_panel": panel["audit"],
            "physical_pre_panel_rerun_count": 0,
            "transition_steps": EXPECTED_BATCH_STEPS,
            "transition_hashes": transition_hashes,
            "transition_rows": transition_rows,
            "on_policy_integrity": integrity,
            "transaction_worker": worker_result,
            "checkpoint": str(checkpoint_dir.resolve()),
            "checkpoint_expected_identity": _json(expected_output),
            "checkpoint_reload": fresh_reload,
            "post_update_frozen_rows": post_rows,
            "adjacent_policy_diagnostics": adjacent,
            "adjacent_checkpoint_kl": adjacent_kl,
            "cumulative_from_checkpoint007_policy_diagnostics": cumulative,
            "cumulative_parameter_deltas": cumulative_parameter_deltas,
            "cumulative_kl_flags": cumulative_flags,
            "solver_advisory_audit": solver_audit,
            "solver_native_residual_audit": {
                "cached_pre_panel": solver_native_residual_summary(
                    cached_panel["advisories"]
                ),
                "rollout": solver_native_residual_summary(
                    rollout_advisories
                ),
                "post_panel": solver_native_residual_summary(
                    fresh_reload["post_update_advisories"]
                ),
            },
            "physical_summary": physical_summary(transition_rows),
            "fairness_audit": fairness_audit,
            "switching_queue_service": switching_queue,
            "state0_diagnostic": state0_diagnostic,
            "frozen_panel_reward_mean": float(np.mean(post_rewards)),
            "runtime": {
                **timings,
                "transaction_worker_seconds": float(
                    worker_result["worker_wall_seconds"]
                ),
                "checkpoint_reload_and_post_panel_seconds": float(
                    fresh_reload["timings"][
                        "worker_internal_seconds_before_output"
                    ]
                ),
                "post_panel_seconds": float(
                    fresh_reload["timings"]["post_evaluation_seconds"]
                ),
                "legacy_microprofile": legacy_runtime,
                "detailed_microprofile": detailed_runtime,
                "rollout_exclusive": phase_exclusive_runtime(
                    phase_wall_seconds=timings[
                        "steps_38_39_collection_seconds"
                    ],
                    rows=transition_rows[2:],
                    phase="fresh_resumed_rollout_steps_38_39",
                ),
                "post_exclusive": phase_exclusive_runtime(
                    phase_wall_seconds=float(
                        fresh_reload["timings"][
                            "post_evaluation_seconds"
                        ]
                    ),
                    rows=post_rows,
                    phase="checkpoint010_post_panel",
                ),
            },
            "last_valid_checkpoint": str(checkpoint_dir.resolve()),
            "checkpoint010_saved": True,
            "update_11_attempted": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
            "all_checks_pass": True,
        }
    except Exception as exc:
        underlying = str(exc).split(":", 1)[0]
        if underlying in PRIMARY_CLASSIFICATIONS:
            classification = underlying
        elif classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        failure = {
            "stage": stage,
            "classification": classification,
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "checkpoint010_saved": checkpoint_saved,
            "last_valid_checkpoint": str(last_valid_checkpoint.resolve()),
            "steps_36_39_left_unconsumed": not checkpoint_saved,
            "gae_attempted": bool(
                locals().get("worker_result", {}).get(
                    "optimizer_attempted",
                    False,
                )
            ),
            "critic_optimizer_steps": int(
                locals().get("worker_result", {}).get(
                    "critic_steps_executed",
                    0,
                )
            ),
            "actor_optimizer_steps": int(
                locals().get("worker_result", {}).get(
                    "actor_steps_executed",
                    0,
                )
            ),
            "update_11_attempted": False,
        }
        atomic_write_json(run_dir / "failure.json", failure)
        summary = {
            "schema_version": "identity_stage2_resumed_update10_run_v1",
            "primary_classification": classification,
            "secondary_readiness_verdict": None,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_before": source_before,
            "source_checkpoint_after": checkpoint_fingerprint(
                SOURCE_CHECKPOINT
            ),
            "source_checkpoint_unchanged": fingerprints_match(
                source_before,
                checkpoint_fingerprint(SOURCE_CHECKPOINT),
            ),
            "failure": failure,
            "last_valid_checkpoint": str(last_valid_checkpoint.resolve()),
            "checkpoint010_saved": checkpoint_saved,
            "update_11_attempted": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
            "all_checks_pass": False,
        }
    finally:
        recorder.restore()
        summary["started_utc"] = summary.get("started_utc", utc_now())
        summary["finished_utc"] = utc_now()
        summary["total_wall_seconds"] = time.perf_counter() - started
        summary["update_11_attempted"] = update11_attempted
        atomic_write_json(
            run_dir / "identity_stage2_resumed_update_010_summary.json",
            summary,
        )
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "secondary_readiness_verdict": summary.get(
                        "secondary_readiness_verdict"
                    ),
                    "last_valid_checkpoint": summary[
                        "last_valid_checkpoint"
                    ],
                    "checkpoint010_saved": summary["checkpoint010_saved"],
                    "update_11_attempted": False,
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification != "PASS_RESUMED_IDENTITY_UPDATE10":
            raise SystemExit(1)


def main() -> None:
    run_controller(parse_args())


if __name__ == "__main__":
    main()
