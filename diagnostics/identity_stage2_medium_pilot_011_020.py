from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
import traceback
from typing import Any, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics.identity_stage2_update5 import (
    Stage2CanonicalRecorder,
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.layer1_five_update_smoke import (
    capture_training_hashes,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    atomic_write_json,
    atomic_write_text,
    compact_source_identity,
    utc_now,
    write_csv,
)
from train.continuous_stage1_common import semantic_value_sha256


SOURCE_COMMIT = "4cb621b6e393e714c6ad00dfde8a4fbfbaf8b4c7"
SOURCE_BRANCH = "codex/policy-projection-diagnostic-007-010"
OUTPUT_BRANCH = "codex/identity-stage2-medium-pilot-011-020"
SOURCE_UPDATE = 10
UPDATES = tuple(range(11, 21))
EVALUATION_UPDATES = (12, 14, 16, 18, 20)
GLOBAL_STEPS = {
    update: list(range(4 * (update - 1), 4 * update)) for update in UPDATES
}
WALL_BUDGET_SECONDS = 43_200.0
UPDATE_RESERVE_SECONDS = 5_400.0
EVALUATION_RESERVE_SECONDS = 7_200.0
ENDPOINT_MEAN_KL_LIMIT = 0.02
ENDPOINT_MAX_KL_LIMIT = 0.18
HELDOUT_MEAN_REWARD_LIMIT = -0.01
HELDOUT_WORST_REWARD_LIMIT = -0.05
HELDOUT_P10_REWARD_LIMIT = -0.03
WORKER_MODULE = "diagnostics.identity_stage2_medium_pilot_011_020"

SOURCE_CHECKPOINT = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260726_identity_stage2_resumed_update_010_retry01"
    / "update_010/checkpoint_010"
)
SOURCE_EXPECTED_IDENTITY = (
    SOURCE_CHECKPOINT.parent / "checkpoint_010_expected_identity.json"
)
SOURCE_RELOAD_EVIDENCE = (
    SOURCE_CHECKPOINT.parent / "checkpoint_010_reload_and_post_panel.json"
)
DIAGNOSTIC_SUMMARY = (
    ROOT
    / "docs/releases/layer1_policy_projection_diagnostic_007_010_summary.json"
)
HELDOUT_MANIFEST = ROOT / "docs/releases/layer1_heldout_manifest.json"
HELDOUT_POLICY_BASELINE = (
    ROOT / "docs/releases/layer1_heldout_policy_panel_007_010.csv"
)
HELDOUT_PHYSICAL_BASELINE = (
    ROOT / "docs/releases/layer1_heldout_physical_endpoint_007_010.csv"
)
SOURCE_TREND = (
    ROOT / "docs/releases/layer1_identity_stage2_training_trend_004_010.csv"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260728_identity_stage2_medium_pilot_011_020"
)
REPORTS = {
    "markdown": (
        ROOT / "docs/releases/layer1_identity_stage2_medium_pilot_011_020.md"
    ),
    "summary": (
        ROOT
        / "docs/releases/layer1_identity_stage2_medium_pilot_011_020_summary.json"
    ),
    "trend": (
        ROOT / "docs/releases/layer1_identity_stage2_training_trend_004_020.csv"
    ),
    "updates": (
        ROOT
        / "docs/releases/layer1_identity_stage2_medium_pilot_updates_011_020.csv"
    ),
    "evaluations": (
        ROOT
        / "docs/releases/layer1_identity_stage2_medium_pilot_evaluations_012_020.csv"
    ),
    "manifest": (
        ROOT
        / "docs/releases/layer1_identity_stage2_medium_pilot_manifest.json"
    ),
}
PRIMARY_CLASSIFICATIONS = {
    "PASS_IDENTITY_MEDIUM_PILOT_011_020",
    "EARLY_STOP_RUNTIME_BUDGET",
    "EARLY_STOP_ENDPOINT_KL",
    "EARLY_STOP_HELDOUT_MEAN",
    "EARLY_STOP_HELDOUT_WORST",
    "EARLY_STOP_HELDOUT_TAIL",
    "EARLY_STOP_UPDATE_GATE",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_EVALUATION_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_GIT_PREFLIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identity-v8 fixed-budget medium pilot, Updates 11-20"
    )
    parser.add_argument(
        "--mode",
        choices=("run", "transaction", "reload", "finalize-tests"),
        default="run",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--verified-remote-source-hash", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--transaction", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--update", type=int)
    parser.add_argument("--test-results", type=Path)
    return parser.parse_args()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return engine.file_sha256(path)


def _pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def configure_engine() -> None:
    source_summary = _json(DIAGNOSTIC_SUMMARY)
    checkpoint = source_summary["checkpoints"]["10"]
    engine.SOURCE_COMMIT = SOURCE_COMMIT
    engine.SOURCE_BRANCH = SOURCE_BRANCH
    engine.OUTPUT_BRANCH = OUTPUT_BRANCH
    engine.SOURCE_CHECKPOINT = SOURCE_CHECKPOINT.resolve()
    engine.SOURCE_RUN_DIR = SOURCE_CHECKPOINT.parent.resolve()
    engine.SOURCE_EXPECTED_IDENTITY = SOURCE_EXPECTED_IDENTITY.resolve()
    engine.SOURCE_RELOAD_EVIDENCE = SOURCE_RELOAD_EVIDENCE.resolve()
    engine.SOURCE_UPDATE = SOURCE_UPDATE
    engine.UPDATES = UPDATES
    engine.EXPECTED_SOURCE_HASHES = dict(checkpoint["file_hashes"])
    engine.EXPECTED_SOURCE_ENVIRONMENT_HASH = str(
        source_summary["state0_reconstruction"]["scheduler_context_hash"]
    )


def git_preflight(verified_remote_hash: str) -> dict[str, Any]:
    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    status = run("status", "--short")
    branch = run("branch", "--show-current")
    object_type = run("cat-file", "-t", SOURCE_COMMIT)
    commit = run("show", "--no-patch", "--oneline", SOURCE_COMMIT)
    active = [
        name
        for name in (
            "MERGE_HEAD",
            "REBASE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "rebase-apply",
            "rebase-merge",
        )
        if (ROOT / ".git" / name).exists()
    ]
    worktree_rows = [
        row
        for row in status.stdout.splitlines()
        if row.strip() and not row.endswith(".vscode/")
    ]
    checks = {
        "source_commit_present": (
            object_type.returncode == 0
            and object_type.stdout.strip() == "commit"
        ),
        "source_commit_readable": commit.returncode == 0,
        "remote_source_hash_exact": (
            verified_remote_hash.strip() == SOURCE_COMMIT
        ),
        "output_branch_exact": branch.stdout.strip() == OUTPUT_BRANCH,
        "no_active_git_operation": not active,
        "worktree_changes_preservable": all(
            row[:2] in {" M", "M ", "A ", " A", "??"}
            for row in worktree_rows
        ),
    }
    return {
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": branch.stdout.strip(),
        "verified_remote_source_hash": verified_remote_hash.strip(),
        "status_rows": status.stdout.splitlines(),
        "active_operations": active,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def source_checkpoint_audit() -> dict[str, Any]:
    source_summary = _json(DIAGNOSTIC_SUMMARY)
    expected = _json(SOURCE_EXPECTED_IDENTITY)
    (
        config,
        encoder,
        contract,
        paths,
        loaded,
    ) = engine.load_components(SOURCE_CHECKPOINT)
    audit = engine.audit_checkpoint(
        SOURCE_CHECKPOINT,
        SOURCE_UPDATE,
        expected,
        loaded,
    )
    checkpoint = source_summary["checkpoints"]["10"]
    policy, critic, env, policy_rng, rollout, metadata, _state = loaded
    checks = {
        "checkpoint_audit_passed": audit["all_checks_pass"],
        "diagnostic_publication_branch_exact": (
            source_summary["output_branch"] == SOURCE_BRANCH
        ),
        "checkpoint_path_exact": (
            Path(checkpoint["path"]).resolve() == SOURCE_CHECKPOINT.resolve()
        ),
        "file_hashes_exact": (
            engine.checkpoint_file_hashes(paths) == checkpoint["file_hashes"]
        ),
        "actor_counter_10": policy.optimizer_step == 10,
        "critic_counter_10": critic.optimizer_step == 10,
        "consumed_40": rollout.total_consumed == 40,
        "rollout_empty": len(rollout) == 0,
        "actor_optimizer_hash_exact": (
            audit["learner_state"]["actor_optimizer_hash"]
            == checkpoint["actor_optimizer_hash"]
        ),
        "critic_optimizer_hash_exact": (
            audit["learner_state"]["critic_optimizer_hash"]
            == checkpoint["critic_optimizer_hash"]
        ),
        "identity_v8": all(
            (
                metadata.get("checkpoint_provenance", {}).get(
                    "production_basis"
                )
                == diagnostic.EXPECTED_BASIS,
                audit["runtime_identity"]["effective_hbf_algorithm_hash"]
                == diagnostic.EXPECTED_M4_HASH,
                audit["runtime_identity"]["hbf_algorithm_hash_schema"]
                == diagnostic.EXPECTED_M4_SCHEMA,
                audit["runtime_identity"]["realized_gap_schema_version"]
                == engine.EXPECTED_GAP_SCHEMA,
            )
        ),
        "no_v7_or_whitened": (
            "whiten" not in json.dumps(metadata).lower()
            and metadata.get("hbf_algorithm_hash_schema") != "mode_specific_v7"
        ),
        "diagnostic_checkpoint_protection": source_summary[
            "checkpoint_protection"
        ]["all_unchanged"],
    }
    return {
        "checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "expected_identity": expected,
        "audit": audit,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "components": {
            "config": config,
            "encoder": encoder,
            "contract": contract,
            "paths": paths,
            "loaded": loaded,
            "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
            "environment_hash": semantic_value_sha256(
                env.get_full_snapshot()
            ),
        },
    }


def source_cached_panel() -> dict[str, Any]:
    payload = _json(SOURCE_RELOAD_EVIDENCE)
    checks = {
        "fresh_reload_passed": payload.get("all_checks_pass") is True,
        "checkpoint_010": int(payload.get("update", -1)) == 10,
        "four_states": len(payload.get("post_update_frozen_rows", [])) == 4,
        "panel_order": [
            int(row["evaluation_state_id"])
            for row in payload.get("post_update_frozen_rows", [])
        ]
        == [2, 1, 0, 3],
        "all_valid": all(
            row["evaluation_valid"]
            for row in payload.get("post_update_frozen_rows", [])
        ),
        "identity_v8": all(
            row["identity_v8_interval_gate"]["all_checks_pass"]
            for row in payload.get("post_update_frozen_rows", [])
        ),
    }
    if not all(checks.values()):
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: source panel")
    return {
        "checks": checks,
        "cache": engine._source_cache_from_reload(payload),
        "baseline_snapshots": payload[
            "post_update_frozen_observation_snapshots"
        ],
    }


def collect_prior_transition_hashes() -> tuple[set[str], dict[str, Any]]:
    hashes, sources = engine.historical_transition_hashes()
    exact_sources: list[str] = []
    current_report_paths = {
        path.resolve() for path in REPORTS.values()
    }
    pattern = diagnostic.re.compile(
        r'"transition_hash(?:es)?"\s*:\s*(?:"([0-9a-f]{64})"|'
        r'\[([^\]]*)\])'
    )
    for root in (ROOT / "docs/releases", ROOT / "runs/layer1_continuous_16rf"):
        for path in root.rglob("*.json"):
            if (
                path.resolve() in current_report_paths
                or "medium_pilot_011_020" in str(path)
                or path.name.startswith("layer1_stage2_step47_")
                or "stage2_step47_svd_forensic" in str(path)
            ):
                continue
            text = path.read_text(encoding="utf-8")
            found = set()
            for match in pattern.finditer(text):
                if match.group(1):
                    found.add(match.group(1))
                if match.group(2):
                    found.update(
                        diagnostic.re.findall(r"[0-9a-f]{64}", match.group(2))
                    )
            if found:
                hashes.update(found)
                exact_sources.append(str(path.resolve()))
    return hashes, {
        "historical_helper_sources": sources,
        "exact_scanned_sources": exact_sources,
        "prior_hash_count": len(hashes),
    }


def remaining_budget(manifest: dict[str, Any]) -> float:
    return WALL_BUDGET_SECONDS - (
        time.time() - float(manifest["pilot_started_epoch_seconds"])
    )


def new_manifest(run_dir: Path) -> dict[str, Any]:
    return {
        "schema_version": "identity_stage2_medium_pilot_011_020_manifest_v1",
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": OUTPUT_BRANCH,
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "target_updates": list(UPDATES),
        "expected_global_steps": {
            str(update): GLOBAL_STEPS[update] for update in UPDATES
        },
        "evaluation_checkpoints": list(EVALUATION_UPDATES),
        "latest_valid_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "last_accepted_update": 10,
        "accepted_updates": [],
        "attempted_updates": [],
        "incomplete_update": None,
        "transition_hashes": {},
        "checkpoint_hashes": {},
        "evaluation_gate_results": {},
        "focused_test_results": [],
        "pilot_started_epoch_seconds": time.time(),
        "pilot_started_utc": utc_now(),
        "wall_budget_seconds": WALL_BUDGET_SECONDS,
        "update_start_reserve_seconds": UPDATE_RESERVE_SECONDS,
        "evaluation_start_reserve_seconds": EVALUATION_RESERVE_SECONDS,
        "wall_time_usage_seconds": 0.0,
        "remaining_wall_seconds": WALL_BUDGET_SECONDS,
        "stop_reason": None,
        "primary_classification": None,
        "partial_unconsumed_batch_exists": False,
        "resumable": True,
        "resume_update": 11,
        "next_unattempted_update": 11,
        "pending_evaluation_checkpoint": None,
        "update_21_attempted": False,
        "run_dir": str(run_dir.resolve()),
    }


def save_manifest(run_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["wall_time_usage_seconds"] = (
        time.time() - float(manifest["pilot_started_epoch_seconds"])
    )
    manifest["remaining_wall_seconds"] = remaining_budget(manifest)
    atomic_write_json(run_dir / "pilot_manifest.json", manifest)


def load_resume_state(
    run_dir: Path,
    manifest: dict[str, Any],
) -> tuple[
    Path,
    dict[str, Any],
    dict[str, Any],
    dict[int, list[str]],
    list[dict[str, Any]],
]:
    accepted = [int(value) for value in manifest["accepted_updates"]]
    transition_hashes = {
        int(update): list(values)
        for update, values in manifest["transition_hashes"].items()
    }
    results = [
        _json(run_dir / f"update_{update:03d}/accepted_update_result.json")
        for update in accepted
    ]
    if not accepted:
        expected = _json(SOURCE_EXPECTED_IDENTITY)
        cache = source_cached_panel()["cache"]
        return SOURCE_CHECKPOINT, expected, cache, transition_hashes, results
    latest = accepted[-1]
    update_dir = run_dir / f"update_{latest:03d}"
    checkpoint = update_dir / f"checkpoint_{latest:03d}"
    expected = _json(
        update_dir / f"checkpoint_{latest:03d}_expected_identity.json"
    )
    reload_payload = _json(
        update_dir / f"checkpoint_{latest:03d}_reload_and_post_panel.json"
    )
    audit_components = engine.load_components(checkpoint)
    audit = engine.audit_checkpoint(
        checkpoint,
        latest,
        expected,
        audit_components[-1],
    )
    if not audit["all_checks_pass"]:
        raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: resume checkpoint")
    return (
        checkpoint,
        expected,
        engine._source_cache_from_reload(reload_payload),
        transition_hashes,
        results,
    )


def restore_heldout_states(
    config: Any,
    encoder: Any,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], list[dict[str, Any]]]:
    manifest = _json(HELDOUT_MANIFEST)
    records: dict[int, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for entry in manifest["entries"]:
        state_id = int(entry["evaluation_state_id"])
        scenario = diagnostic.make_stage1_scenario(
            config, int(entry["scenario_seed"])
        )
        env = diagnostic.make_stage1_env(
            config,
            scenario,
            hbf_mode=diagnostic.shared.HBF_MODE,
        )
        diagnostic.apply_continuous_initial_placement(
            env, str(entry["initial_placement_mode"])
        )
        elapsed = (
            float(entry["trajectory_offset_slow_steps"])
            * diagnostic.EXECUTED_DURATION
            * float(config.pilot_time + config.data_time)
        )
        env._advance_mobility(elapsed)
        env.continuous_initialization_metadata = {
            "mode": "diagnostic_no_solver_mobility_offset",
            "source_placement_mode": entry["initial_placement_mode"],
            "inherited_stale_warmup_steps": 0,
            "trajectory_offset_warmup_steps": int(
                entry["trajectory_offset_slow_steps"]
            ),
            "warmup_duration_fast_intervals": (
                diagnostic.EXECUTED_DURATION
            ),
            "warmup_elapsed_time_seconds": elapsed,
            "scenario_seed": int(entry["scenario_seed"]),
            "physical_solver_calls": 0,
        }
        snapshot = env.get_full_snapshot()
        encoded = encoder.encode(env.get_top_state())
        observation = diagnostic.update6._encoded_observation(
            encoded,
            label=f"heldout_state_{state_id}",
            state_id=state_id,
        )
        physical_hash = value_hash(
            {
                "user_positions": env.user_positions,
                "object_positions": env.object_positions,
                "current_positions_meters": env.current_positions_meters,
                "mobility_elapsed_time": env.mobility_elapsed_time,
            }
        )
        row_checks = {
            "observation_hash": (
                observation["observation_hash"] == entry["observation_hash"]
            ),
            "snapshot_hash": value_hash(snapshot) == entry["snapshot_hash"],
            "physical_state_hash": (
                physical_hash == entry["physical_state_hash"]
            ),
            "queue_state_hash": (
                value_hash(env.queue_lengths) == entry["queue_state_hash"]
            ),
            "channel_seed": (
                int(env.channel_seed) == int(entry["channel_scenario_seed"])
            ),
        }
        if not all(row_checks.values()):
            raise RuntimeError(
                f"FAIL_EVALUATION_PROVENANCE: held-out state {state_id}"
            )
        records[state_id] = {
            "snapshot": snapshot,
            "metadata": {
                key: entry[key]
                for key in (
                    "evaluation_state_id",
                    "heldout_manifest_index",
                    "scenario_seed",
                    "trajectory_offset",
                    "trajectory_offset_slow_steps",
                    "initial_placement_mode",
                    "channel_scenario_seed",
                    "physical_state_hash",
                    "queue_state_hash",
                    "generator",
                )
            },
        }
        observations.append(observation)
        checks.append({"state_id": state_id, "checks": row_checks})
    recomputed_manifest_hash = diagnostic._sha256_json(
        {
            key: value
            for key, value in manifest.items()
            if key != "manifest_hash"
        }
    )
    if (
        recomputed_manifest_hash != manifest["manifest_hash"]
        or len(observations) != 32
    ):
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: manifest identity")
    manifest["restoration_checks"] = checks
    return manifest, records, observations


def load_bundle(
    checkpoint: Path,
    expected: dict[str, Any],
    update: int,
) -> dict[str, Any]:
    config, encoder, contract, paths, loaded = engine.load_components(checkpoint)
    audit = engine.audit_checkpoint(checkpoint, update, expected, loaded)
    if not audit["all_checks_pass"]:
        raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: evaluation checkpoint")
    policy, critic, env, policy_rng, rollout, metadata, state = loaded
    return {
        "update": update,
        "checkpoint": checkpoint,
        "expected": expected,
        "config": config,
        "encoder": encoder,
        "contract": contract,
        "paths": paths,
        "policy": policy,
        "critic": critic,
        "env": env,
        "policy_rng": policy_rng,
        "rollout": rollout,
        "metadata": metadata,
        "state": state,
        "audit": audit,
    }


def policy_snapshot(
    bundle: dict[str, Any],
    observation: dict[str, Any],
) -> dict[str, Any]:
    encoded = diagnostic.encoded_namespace(observation)
    output = bundle["policy"].forward(
        encoded.features, encoded.fa_embeddings
    )
    raw = np.asarray(output.position_logits[0], dtype=float)
    projection = diagnostic.projection_decomposition(
        bundle["config"],
        encoded.current_positions_meters,
        raw,
        radius_wavelengths=bundle["policy"].position_radius_wavelengths,
    )
    stay_logit = float(output.stay_logits[0])
    stay_probability = float(1.0 / (1.0 + np.exp(-stay_logit)))
    return {
        "raw_mean": raw,
        "position_std": bundle["policy"].position_std_values(),
        "position_log_std": np.log(
            bundle["policy"].position_std_values()
        ),
        "stay_logit": stay_logit,
        "stay_probability": stay_probability,
        "deterministic_stay": bool(stay_probability >= 0.5),
        "target_normalized": projection[
            "final_projected_target_normalized"
        ],
        "target_meters": projection["final_projected_target_m"],
        "raw_physical_m": projection["raw_physical_target_m"],
        "action_hash": projection["action_hash"],
        "placement_hash": projection["placement_hash"],
        "projection": projection,
    }


def _parse_csv_json(value: str) -> Any:
    return json.loads(value)


def cached_policy_baseline() -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with HELDOUT_POLICY_BASELINE.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if int(row["checkpoint"]) != 10:
                continue
            state_id = int(row["state_id"])
            rows[state_id] = {
                "observation_hash": row["observation_hash"],
                "raw_mean": np.asarray(
                    _parse_csv_json(row["raw_position_mean"]), dtype=float
                ),
                "position_std": np.exp(
                    np.asarray(
                        _parse_csv_json(row["position_log_std"]), dtype=float
                    )
                ),
                "stay_logit": float(row["stay_logit"]),
                "stay_probability": float(row["stay_probability"]),
                "deterministic_stay": row["deterministic_stay"].lower()
                == "true",
                "target_normalized": np.asarray(
                    _parse_csv_json(row["projected_placement_normalized"]),
                    dtype=float,
                ),
                "action_hash": row["action_hash"],
                "placement_hash": row["placement_hash"],
                "clip_count": int(row["clip_count"]),
                "sorting_reorder_count": int(row["sorting_reorder_count"]),
                "collision_adjustment_count": int(
                    row["collision_adjustment_count"]
                ),
            }
    if len(rows) != 32:
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: policy baseline")
    return rows


def verify_policy_baseline(
    source_bundle: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    baseline: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    checks = []
    learner_before = capture_training_hashes(
        source_bundle["policy"], source_bundle["critic"]
    )
    for observation in observations:
        state_id = int(observation["state_id"])
        cached = baseline[state_id]
        actual = policy_snapshot(source_bundle, observation)
        row_checks = {
            "observation_hash": (
                observation["observation_hash"]
                == cached["observation_hash"]
            ),
            "raw_mean": np.array_equal(
                actual["raw_mean"], cached["raw_mean"]
            ),
            "position_std": np.array_equal(
                actual["position_std"], cached["position_std"]
            ),
            "stay_logit": actual["stay_logit"] == cached["stay_logit"],
            "action_hash": actual["action_hash"] == cached["action_hash"],
            "placement_hash": (
                actual["placement_hash"] == cached["placement_hash"]
            ),
            "target_normalized": np.array_equal(
                actual["target_normalized"],
                cached["target_normalized"],
            ),
        }
        if not all(row_checks.values()):
            raise RuntimeError(
                f"FAIL_EVALUATION_PROVENANCE: policy cache state {state_id}"
            )
        checks.append({"state_id": state_id, "checks": row_checks})
    if capture_training_hashes(
        source_bundle["policy"], source_bundle["critic"]
    ) != learner_before:
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: source mutation")
    return {
        "row_count": len(checks),
        "checks": checks,
        "all_checks_pass": True,
        "cache_sha256": _sha256(HELDOUT_POLICY_BASELINE),
    }


def endpoint_policy_evaluation(
    bundle: dict[str, Any],
    observations: Sequence[dict[str, Any]],
    baseline: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    learner_before = capture_training_hashes(
        bundle["policy"], bundle["critic"]
    )
    for observation in observations:
        state_id = int(observation["state_id"])
        old = baseline[state_id]
        current = policy_snapshot(bundle, observation)
        kl = diagnostic.gaussian_bernoulli_kl(old, current)
        target_delta = (
            np.asarray(current["target_normalized"])
            - np.asarray(old["target_normalized"])
        )
        projection = current["projection"]
        rows.append(
            {
                "checkpoint": int(bundle["update"]),
                "state_id": state_id,
                "observation_hash": observation["observation_hash"],
                "endpoint_position_kl": kl["position_kl"],
                "endpoint_stay_kl": kl["stay_kl"],
                "endpoint_combined_kl": kl["combined_kl"],
                "stay_probability_010": old["stay_probability"],
                "stay_probability_current": current["stay_probability"],
                "stay_bit_010": old["deterministic_stay"],
                "stay_bit_current": current["deterministic_stay"],
                "stay_bit_changed": (
                    old["deterministic_stay"]
                    != current["deterministic_stay"]
                ),
                "action_hash_current": current["action_hash"],
                "placement_hash_current": current["placement_hash"],
                "raw_target_displacement_l2_m": float(
                    np.linalg.norm(
                        np.asarray(current["raw_physical_m"])
                        - diagnostic.normalized_to_continuous_positions(
                            np.asarray(old["target_normalized"]),
                            bundle["config"],
                        )
                    )
                ),
                "projected_placement_displacement_l2_normalized": float(
                    np.linalg.norm(target_delta)
                ),
                "moved_coordinate_count": int(
                    np.count_nonzero(np.abs(target_delta) > 1.0e-15)
                ),
                "clip_count_current": int(projection["clip_count"]),
                "sorting_reorder_count_current": int(
                    projection["sorting_reorder_count"]
                ),
                "collision_adjustment_count_current": int(
                    projection["collision_adjustment_count"]
                ),
                "clip_regime_changed": (
                    int(projection["clip_count"]) != old["clip_count"]
                ),
                "sorting_regime_changed": (
                    int(projection["sorting_reorder_count"])
                    != old["sorting_reorder_count"]
                ),
                "collision_regime_changed": (
                    int(projection["collision_adjustment_count"])
                    != old["collision_adjustment_count"]
                ),
            }
        )
    if capture_training_hashes(
        bundle["policy"], bundle["critic"]
    ) != learner_before:
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: policy panel mutation")
    values = np.asarray(
        [row["endpoint_combined_kl"] for row in rows], dtype=float
    )
    return rows, {
        "state_count": len(rows),
        "endpoint_mean_kl": float(np.mean(values)),
        "endpoint_max_kl": float(np.max(values)),
        "stay_bit_change_count": int(
            sum(row["stay_bit_changed"] for row in rows)
        ),
        "all_finite": bool(np.all(np.isfinite(values))),
        "definition": (
            "mean/max over 32 states of KL_position(pi_010||pi_current) "
            "+ KL_stay(pi_010||pi_current); duration KL excluded"
        ),
    }


def cached_physical_baseline() -> dict[int, dict[str, Any]]:
    json_fields = {
        "advisory_categories",
        "final_queue_bits",
        "physical_gates",
        "q_abs",
        "q_rel",
        "queue_arrivals_bits",
        "queue_drops_bits",
        "queue_service_bits",
        "solver_statuses",
        "total_power_w_by_interval",
    }
    float_fields = {
        "communication_rate_bps",
        "fairness_penalty",
        "movement_distance_m",
        "reward",
        "sensing_utility",
        "switching_energy_joules",
        "switching_time_seconds",
    }
    rows: dict[int, dict[str, Any]] = {}
    with HELDOUT_PHYSICAL_BASELINE.open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for raw in csv.DictReader(handle):
            if int(raw["checkpoint"]) != 10:
                continue
            row: dict[str, Any] = dict(raw)
            for field in json_fields:
                row[field] = _parse_csv_json(raw[field])
            for field in float_fields:
                row[field] = float(raw[field])
            row["state_id"] = int(raw["state_id"])
            row["checkpoint"] = 10
            row["actual_hbf_valid"] = (
                raw["actual_hbf_valid"].lower() == "true"
            )
            rows[row["state_id"]] = row
    if len(rows) != 8 or not all(
        row["actual_hbf_valid"] for row in rows.values()
    ):
        raise RuntimeError("FAIL_EVALUATION_PROVENANCE: physical baseline")
    return rows


def verify_physical_baseline(
    manifest: dict[str, Any],
    baseline: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    entries = manifest["entries"][:8]
    checks = {
        "exact_eight": len(baseline) == 8,
        "state_ids": sorted(baseline)
        == [int(entry["evaluation_state_id"]) for entry in entries],
        "observation_hashes": all(
            baseline[int(entry["evaluation_state_id"])]["observation_hash"]
            == entry["observation_hash"]
            for entry in entries
        ),
        "all_valid": all(
            row["actual_hbf_valid"] for row in baseline.values()
        ),
        "checkpoint_010_only": all(
            row["checkpoint"] == 10 for row in baseline.values()
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "cache_sha256": _sha256(HELDOUT_PHYSICAL_BASELINE),
    }


def periodic_physical_evaluation(
    run_dir: Path,
    bundle: dict[str, Any],
    manifest: dict[str, Any],
    records: dict[int, dict[str, Any]],
    baseline: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    update = int(bundle["update"])
    evaluation_dir = run_dir / f"evaluation_{update:03d}"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = [
        int(entry["evaluation_state_id"]) for entry in manifest["entries"][:8]
    ]
    identity = diagnostic._sha256_json(
        {
            "manifest_hash": manifest["manifest_hash"],
            "checkpoint": update,
            "checkpoint_hashes": engine.checkpoint_file_hashes(
                bundle["paths"]
            ),
            "state_ids": selected_ids,
        }
    )
    progress_path = evaluation_dir / "physical_progress.json"
    rows = diagnostic._load_progress(progress_path, identity)
    completed = {int(row["state_id"]) for row in rows}
    checkpoint_before = checkpoint_fingerprint(bundle["checkpoint"])
    training_before = capture_training_hashes(
        bundle["policy"], bundle["critic"]
    )
    for state_id in selected_ids:
        if state_id in completed:
            continue
        row = diagnostic._physical_row(
            bundle,
            records[state_id],
            state_id=state_id,
            stage_name=f"medium_pilot_checkpoint_{update:03d}_endpoint",
            source_tree_hash=bundle["expected"]["checkpoint_provenance"][
                "implementation_identity"
            ]["source_tree_hash"],
        )
        rows.append(row)
        diagnostic._save_progress(progress_path, identity, rows)
        print(
            json.dumps(
                {
                    "phase": "periodic_physical",
                    "checkpoint": update,
                    "completed": len(rows),
                    "total": len(selected_ids),
                    "state_id": state_id,
                    "reward": row["reward"],
                    "valid": row["actual_hbf_valid"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    checkpoint_after = checkpoint_fingerprint(bundle["checkpoint"])
    if (
        not fingerprints_match(checkpoint_before, checkpoint_after)
        or capture_training_hashes(bundle["policy"], bundle["critic"])
        != training_before
    ):
        raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: evaluation mutation")
    current = {int(row["state_id"]): row for row in rows}
    deltas = [
        {
            "state_id": state_id,
            "reward_delta": float(
                current[state_id]["reward"] - baseline[state_id]["reward"]
            ),
            "sensing_delta": float(
                current[state_id]["sensing_utility"]
                - baseline[state_id]["sensing_utility"]
            ),
            "communication_delta_bps": float(
                current[state_id]["communication_rate_bps"]
                - baseline[state_id]["communication_rate_bps"]
            ),
        }
        for state_id in selected_ids
    ]
    reward_deltas = np.asarray(
        [row["reward_delta"] for row in deltas], dtype=float
    )
    queue_gate = all(
        np.all(np.asarray(row["queue_drops_bits"], dtype=float) == 0.0)
        and np.all(np.asarray(row["final_queue_bits"], dtype=float) >= 0.0)
        and np.all(
            np.asarray(row["final_queue_bits"], dtype=float)
            <= float(row["queue_capacity_bits_per_user"])
        )
        for row in rows
    )
    solver_gate = all(
        int(row["svd_count"]) == 0
        and int(row["retry_count"]) == 0
        and int(row["fallback_count"]) == 0
        and int(row["invalid_candidate_count"]) == 0
        and int(row["accepted_invalid_covariance_count"]) == 0
        and int(row["fatal_or_unknown_advisory_count"]) == 0
        for row in rows
    )
    physical_gate = all(
        row["actual_hbf_valid"]
        and int(row["invalid_log2_warning_count"]) == 0
        and all(bool(value) for value in row["physical_gates"].values())
        and all(
            bool(interval["hard_postchecks_all_passed"])
            and bool(interval["factorization_valid"])
            and bool(interval["actual_hbf_reward_authority_confirmed"])
            and interval["M4_effective_hash"]
            == diagnostic.EXPECTED_M4_HASH
            and interval["hbf_algorithm_hash_schema"]
            == diagnostic.EXPECTED_M4_SCHEMA
            and interval["realized_gap_schema_version"]
            == engine.EXPECTED_GAP_SCHEMA
            for interval in row["interval_safety"]
        )
        for row in rows
    )
    summary = {
        "state_count": len(rows),
        "reward_differences": deltas,
        "mean_reward_delta": float(np.mean(reward_deltas)),
        "worst_reward_delta": float(np.min(reward_deltas)),
        "p10_reward_delta": float(
            np.quantile(reward_deltas, 0.10, method="linear")
        ),
        "improved_count": int(np.count_nonzero(reward_deltas > 1.0e-12)),
        "degraded_count": int(np.count_nonzero(reward_deltas < -1.0e-12)),
        "unchanged_count": int(
            np.count_nonzero(np.abs(reward_deltas) <= 1.0e-12)
        ),
        "all_physical_valid": physical_gate,
        "queue_service_gate": queue_gate,
        "solver_safety_gate": solver_gate,
        "checkpoint_unchanged": True,
        "evaluation_wall_seconds": float(
            sum(row["evaluation_wall_seconds"] for row in rows)
        ),
    }
    return rows, summary


def periodic_gate(
    policy: dict[str, Any],
    physical: dict[str, Any],
) -> tuple[str | None, dict[str, bool]]:
    checks = {
        "endpoint_mean_kl": (
            policy["endpoint_mean_kl"] <= ENDPOINT_MEAN_KL_LIMIT
        ),
        "endpoint_max_kl": (
            policy["endpoint_max_kl"] <= ENDPOINT_MAX_KL_LIMIT
        ),
        "heldout_mean_reward": (
            physical["mean_reward_delta"] >= HELDOUT_MEAN_REWARD_LIMIT
        ),
        "heldout_worst_reward": (
            physical["worst_reward_delta"] >= HELDOUT_WORST_REWARD_LIMIT
        ),
        "heldout_p10_reward": (
            physical["p10_reward_delta"] >= HELDOUT_P10_REWARD_LIMIT
        ),
        "physical_validity": physical["all_physical_valid"],
        "queue_service": physical["queue_service_gate"],
        "solver_safety": physical["solver_safety_gate"],
    }
    if not checks["endpoint_mean_kl"] or not checks["endpoint_max_kl"]:
        return "EARLY_STOP_ENDPOINT_KL", checks
    if not checks["heldout_mean_reward"]:
        return "EARLY_STOP_HELDOUT_MEAN", checks
    if not checks["heldout_worst_reward"]:
        return "EARLY_STOP_HELDOUT_WORST", checks
    if not checks["heldout_p10_reward"]:
        return "EARLY_STOP_HELDOUT_TAIL", checks
    if not (
        checks["physical_validity"]
        and checks["queue_service"]
        and checks["solver_safety"]
    ):
        return "FAIL_NUMERICAL_OR_SAFETY", checks
    return None, checks


def run_periodic_evaluation(
    run_dir: Path,
    update_result: dict[str, Any],
    checkpoint: Path,
    expected: dict[str, Any],
    source_bundle: dict[str, Any],
    heldout_manifest: dict[str, Any],
    records: dict[int, dict[str, Any]],
    observations: Sequence[dict[str, Any]],
    policy_baseline: dict[int, dict[str, Any]],
    physical_baseline: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    update = int(update_result["update"])
    started = time.perf_counter()
    bundle = load_bundle(checkpoint, expected, update)
    checkpoint_before = checkpoint_fingerprint(checkpoint)
    policy_rows, policy_summary = endpoint_policy_evaluation(
        bundle, observations, policy_baseline
    )
    physical_rows, physical_summary = periodic_physical_evaluation(
        run_dir,
        bundle,
        heldout_manifest,
        records,
        physical_baseline,
    )
    checkpoint_after = checkpoint_fingerprint(checkpoint)
    if not fingerprints_match(checkpoint_before, checkpoint_after):
        raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: periodic evaluation")
    classification, gate_checks = periodic_gate(
        policy_summary, physical_summary
    )
    frozen_rows = update_result["post_update_frozen_rows"]
    state0 = next(
        row for row in frozen_rows if int(row["evaluation_state_id"]) == 0
    )
    result = {
        "schema_version": "identity_stage2_medium_periodic_evaluation_v1",
        "checkpoint": update,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_before": checkpoint_before,
        "checkpoint_after": checkpoint_after,
        "checkpoint_unchanged": True,
        "frozen_panel_order": [
            int(row["evaluation_state_id"]) for row in frozen_rows
        ],
        "frozen_panel_all_valid": all(
            row["evaluation_valid"] for row in frozen_rows
        ),
        "frozen_panel_rows": frozen_rows,
        "state0_watch": {
            "observation_hash": state0["observation_hash"],
            "reward": state0["final_reward"],
            "sensing_utility": state0["sensing_utility"],
            "stay_probability": state0["policy_distribution_parameters"][
                "stay_probability"
            ],
            "stay": state0["deterministic_policy_action"]["stay"],
            "action_hash": state0["deterministic_policy_action_hash"],
            "placement_hash": state0["projected_placement_hash"],
            "movement_distance_m": state0["mean_element_displacement_m"],
            "q_abs": state0["q_abs_by_target_by_interval"],
            "q_rel": state0["q_rel_by_target_by_interval"],
            "communication_rate_bps": state0[
                "mean_communication_rate_bps"
            ],
        },
        "policy_rows": policy_rows,
        "policy_summary": policy_summary,
        "physical_rows": physical_rows,
        "physical_summary": physical_summary,
        "gate_checks": gate_checks,
        "gate_classification": classification,
        "all_checks_pass": classification is None,
        "evaluation_wall_seconds": time.perf_counter() - started,
        "source_checkpoint_010_unchanged": fingerprints_match(
            source_bundle["source_fingerprint"],
            checkpoint_fingerprint(SOURCE_CHECKPOINT),
        ),
    }
    atomic_write_json(
        run_dir / f"evaluation_{update:03d}/evaluation_result.json",
        result,
    )
    return result


def parse_junit(path: Path) -> dict[str, Any]:
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        raise RuntimeError("pytest JUnit suite is missing")
    tests = int(suite.attrib.get("tests", 0))
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))
    skipped = int(suite.attrib.get("skipped", 0))
    return {
        "collected": tests,
        "passed": tests - failures - errors - skipped,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
        "xfailed": 0,
        "junit": str(path.resolve()),
    }


def run_focused_tests(run_dir: Path, label: str) -> dict[str, Any]:
    junit = run_dir / f"pytest_focused_{label}.xml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_identity_stage2_medium_pilot_011_020.py",
        "tests/test_identity_stage2_resume_update10.py",
        "-q",
        f"--junitxml={junit}",
    ]
    started = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    atomic_write_text(run_dir / f"pytest_focused_{label}.stdout.log", process.stdout)
    atomic_write_text(run_dir / f"pytest_focused_{label}.stderr.log", process.stderr)
    result = parse_junit(junit)
    result.update(
        {
            "label": label,
            "returncode": process.returncode,
            "wall_seconds": time.perf_counter() - started,
            "passed_gate": process.returncode == 0,
        }
    )
    if process.returncode != 0:
        raise RuntimeError(f"EARLY_STOP_UPDATE_GATE: focused tests {label}")
    return result


def _interval_identity_ok(interval: dict[str, Any]) -> bool:
    return bool(
        interval.get("m4_stage2_parameterization_used")
        == "identity_zero_slack"
        and interval.get("M4_effective_hash") == diagnostic.EXPECTED_M4_HASH
        and interval.get("hbf_algorithm_hash_schema")
        == diagnostic.EXPECTED_M4_SCHEMA
        and interval.get("realized_gap_schema_version")
        == engine.EXPECTED_GAP_SCHEMA
    )


def audit_partial_unconsumed_batch(
    run_dir: Path,
    update: int,
    source_checkpoint: Path,
    source_expected: dict[str, Any],
    prior_transition_hashes: set[str],
) -> dict[str, Any]:
    package_dir = run_dir / f"update_{update:03d}/transition_packages"
    paths = sorted(package_dir.glob(f"update_{update:03d}_transition_*.pkl"))
    packages: list[dict[str, Any]] = []
    package_audits: list[dict[str, Any]] = []
    expected_steps = GLOBAL_STEPS[update][: len(paths)]
    training_hashes = source_expected["training_hashes"]
    for index, path in enumerate(paths):
        package = _pickle(path)
        packages.append(package)
        compact_path = path.with_suffix(".json")
        compact = _json(compact_path)
        transition = package["transition"]
        exported = package["exported_transition"]
        intervals = list(exported["hbf_interval_audit"])
        advisories = list(package["advisory_audit"])
        transition_hash = str(exported["transition_hash"])
        checks = {
            "path_and_compact_exact": (
                path.resolve()
                == (
                    package_dir
                    / f"update_{update:03d}_transition_{index:03d}.pkl"
                ).resolve()
                and compact_path.is_file()
            ),
            "schema_exact": (
                package.get("schema_version")
                == "soft_fairness_success_transition_replay_v1"
            ),
            "update_index_step_exact": (
                int(package.get("update", -1)) == update
                and int(package.get("transition_index", -1)) == index
                and int(package.get("transition_offset", -1)) == index
                and int(package.get("global_step", -1))
                == expected_steps[index]
            ),
            "source_checkpoint_exact": (
                Path(package["source_checkpoint"]).resolve()
                == source_checkpoint.resolve()
            ),
            "source_checkpoint_hashes_exact": (
                package["source_checkpoint_hashes"]
                == source_expected["file_hashes"]
            ),
            "source_policy_and_critic_exact": (
                package["source_policy_hash"]
                == training_hashes["actor_parameter_hash"]
                and package["source_critic_hash"]
                == training_hashes["critic_parameter_hash"]
            ),
            "transition_hash_exact": (
                transition_hash
                == value_hash(transition)
                == compact["transition_hash"]
            ),
            "no_optimizer_or_gae_attachment": not any(
                token in key.lower()
                for key in package
                for token in ("optimizer", "gae", "checkpoint_persistence")
            ),
            "duration_exact_and_masked": (
                int(transition["duration_action"]) == 2
                and int(transition["selected_duration"]) == 2
                and int(exported["executed_duration"]) == 2
                and transition["duration_head_policy_gradient_masked"] is True
            ),
            "complete_pre_post_and_rng_state": (
                bool(package.get("pre_state_hash"))
                and bool(package.get("pre_action_continuation_state"))
                and bool(package.get("post_action_continuation_state"))
                and package["pre_state_hash"]
                == exported["pre_state_hash"]
                == compact["pre_action_state_identifier"]
                and package["post_action_state_identifier"]
                == exported["next_state_hash"]
                == compact["post_action_state_identifier"]
                and all(
                    package.get(key) is not None
                    for key in (
                        "policy_rng_state",
                        "numpy_rng_state",
                        "python_rng_state",
                    )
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
            "interval_provenance_complete": (
                len(package.get("interval_provenance", [])) == 2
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
            "reward_done_bootstrap_present": (
                float(transition["reward"]) == float(exported["reward"])
                and "terminated" in transition
                and "truncated" in transition
                and np.isfinite(float(transition["next_value_estimate"]))
            ),
            "hard_gates_passed": (
                exported["hard_gate_checks"]["all_checks_pass"] is True
                and exported["identity_v8_interval_gate"][
                    "all_checks_pass"
                ]
                is True
            ),
            "identity_v8_every_interval": (
                len(intervals) == 2
                and all(_interval_identity_ok(interval) for interval in intervals)
            ),
            "solver_advisories_nonfatal": all(
                row.get("advisory_fatal") is False
                and row.get("advisory_known") is True
                and row.get("advisory_mapping_complete") is True
                for row in advisories
            ),
            "compact_links_exact_package": (
                Path(compact["full_replay_package"]).resolve()
                == path.resolve()
            ),
        }
        package_audits.append(
            {
                "transition_index": index,
                "global_step": int(package["global_step"]),
                "transition_hash": transition_hash,
                "package_path": str(path.resolve()),
                "package_sha256": _sha256(path),
                "compact_path": str(compact_path.resolve()),
                "compact_sha256": _sha256(compact_path),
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

    transition_hashes = [
        row["exported_transition"]["transition_hash"] for row in packages
    ]
    chain_continuity = all(
        semantic_value_sha256(left["post_action_continuation_state"])
        == semantic_value_sha256(right["pre_action_continuation_state"])
        for left, right in zip(packages, packages[1:])
    )
    update_dir = run_dir / f"update_{update:03d}"
    forbidden_outputs = {
        "transaction_package": (
            update_dir / f"update_{update:03d}_transaction.pkl"
        ).exists(),
        "transaction_worker_result": (
            update_dir / f"update_{update:03d}_transaction_worker_result.json"
        ).exists(),
        "checkpoint": (
            update_dir / f"checkpoint_{update:03d}"
        ).exists(),
        "expected_identity": (
            update_dir / f"checkpoint_{update:03d}_expected_identity.json"
        ).exists(),
    }
    checks = {
        "exact_complete_package_count": len(packages) == 3,
        "exact_steps": [
            int(package["global_step"]) for package in packages
        ]
        == GLOBAL_STEPS[update][:3],
        "unique_transition_hashes": (
            len(transition_hashes) == len(set(transition_hashes)) == 3
        ),
        "no_historical_or_accepted_overlap": not (
            prior_transition_hashes.intersection(transition_hashes)
        ),
        "continuation_chain_exact": chain_continuity,
        "all_packages_pass": all(
            row["all_checks_pass"] for row in package_audits
        ),
        "no_transaction_or_checkpoint_output": not any(
            forbidden_outputs.values()
        ),
    }
    return {
        "schema_version": "identity_stage2_partial_update012_audit_v1",
        "update": update,
        "source_checkpoint": str(source_checkpoint.resolve()),
        "complete_unconsumed_package_count": len(packages),
        "expected_complete_batch_size": 4,
        "global_steps": [
            int(package["global_step"]) for package in packages
        ],
        "transition_hashes": transition_hashes,
        "package_audits": package_audits,
        "forbidden_outputs": forbidden_outputs,
        "gae_attempted": False,
        "actor_optimizer_steps": 0,
        "critic_optimizer_steps": 0,
        "incomplete_batch_consumed": False,
        "failed_action_discarded": False,
        "replacement_action_collected": False,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def audit_terminal_failure(run_dir: Path, update: int) -> dict[str, Any]:
    update_dir = run_dir / f"update_{update:03d}"
    context_path = (
        update_dir
        / "transition_packages"
        / f"update_{update:03d}_transition_003_failure_context.json"
    )
    context = _json(context_path)
    failure_row = context["failure_manifest"]["failures"][0]
    failure_dir = ROOT / failure_row["directory"]
    summary_path = failure_dir / "failure_summary.json"
    attempts_path = failure_dir / "solver_attempts.json"
    failure_summary = _json(summary_path)
    interval_rows = _json(attempts_path)
    failed_intervals = [
        row for row in interval_rows if row.get("hbf_status") == "failed"
    ]
    failed_interval = failed_intervals[0]
    attempts = list(failed_interval["stage2_candidate_attempts"])
    primary = next(row for row in attempts if row["attempt_name"] == "primary")
    fallback = next(
        row
        for row in attempts
        if row["attempt_name"] == "fallback_after_primary_exception"
    )
    psd = fallback["first_psd_violation_before_repair"]
    svd_count = sum(
        "SVD error" in str(row.get("solver_exception", ""))
        for row in attempts
    )
    fallback_count = sum(
        "fallback" in str(row.get("attempt_name", "")).lower()
        for row in attempts
    )
    retry_count = sum(
        "retry" in str(row.get("attempt_name", "")).lower()
        for row in attempts
    )
    checks = {
        "failed_action_exact": (
            int(context["pre_context"]["global_step"]) == GLOBAL_STEPS[update][3]
            and int(context["pre_context"]["transition_index"]) == 3
            and int(failure_row["global_step"]) == GLOBAL_STEPS[update][3]
        ),
        "null_hbf_utility_exact": (
            failure_summary["exception_message"]
            == "null HBF utility cannot enter on-policy rollout"
            and failure_row["exception_message"]
            == "null HBF utility cannot enter on-policy rollout"
        ),
        "primary_clarabel_svd_exact": (
            primary["solver"] == "CLARABEL"
            and primary["solver_status"] == "exception"
            and primary["solver_exception"]
            == "PanicException: SVD error: SVD(1)"
        ),
        "fallback_material_psd_failure_exact": (
            fallback["candidate_acceptance_status"]
            == "fallback_candidate_material_psd_failure"
            and fallback["candidate_failure_reason"] == "psd_within_tolerance"
            and fallback["candidate_passed_all_postchecks"] is False
            and psd["psd_repair_eligible"] is False
            and psd["psd_within_acceptance_tolerance"] is False
        ),
        "failed_action_not_discarded": (
            context["failed_action_discarded"] is False
        ),
        "no_replacement_or_consumption": (
            context["replacement_collected"] is False
            and context["incomplete_batch_consumed"] is False
        ),
        "optimizer_forbidden": failure_row["optimizer_step_forbidden"] is True,
    }
    return {
        "schema_version": "identity_stage2_update012_terminal_failure_v1",
        "update": update,
        "transition_index": int(context["pre_context"]["transition_index"]),
        "global_step": int(context["pre_context"]["global_step"]),
        "source_checkpoint": context["pre_context"]["source_checkpoint"],
        "source_policy_hash": context["pre_context"]["source_policy_hash"],
        "source_critic_hash": context["pre_context"]["source_critic_hash"],
        "pre_state_hash": context["pre_context"]["pre_state_hash"],
        "exception_type": failure_summary["exception_type"],
        "exception_message": failure_summary["exception_message"],
        "failed_interval_index": failed_interval["interval_index"],
        "first_failed_invariant": failed_interval["first_failed_invariant"],
        "svd_count": svd_count,
        "retry_count": retry_count,
        "fallback_count": fallback_count,
        "invalid_candidate_count": 1,
        "accepted_invalid_covariance_count": 0,
        "primary_solver": primary["solver"],
        "primary_solver_exception": primary["solver_exception"],
        "fallback_status": fallback["candidate_acceptance_status"],
        "fallback_minimum_eigenvalue": psd["minimum_eigenvalue"],
        "fallback_psd_acceptance_tolerance_effective": psd[
            "psd_acceptance_tolerance_effective"
        ],
        "failure_context_path": str(context_path.resolve()),
        "failure_context_sha256": _sha256(context_path),
        "failure_summary_path": str(summary_path.resolve()),
        "failure_summary_sha256": _sha256(summary_path),
        "solver_attempts_path": str(attempts_path.resolve()),
        "solver_attempts_sha256": _sha256(attempts_path),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def _transition_protocol_metrics(result: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for transition_row in result["transition_rows"]:
        package = _pickle(Path(transition_row["transition_package"]))
        fields = package["post_action_continuation_state"]["fields"]
        queue_lengths = np.asarray(fields["queue_lengths"], dtype=float)
        arrivals = np.asarray(fields["last_queue_arrivals"], dtype=float)
        served = np.asarray(fields["last_served_bits"], dtype=float)
        dropped = np.asarray(fields["last_dropped_bits"], dtype=float)
        rows.append(
            {
                "tau_sw": float(fields["last_tau_sw"]),
                "e_sw": float(fields["last_e_sw"]),
                "queue_bits": float(np.sum(queue_lengths)),
                "max_user_queue_bits": float(np.max(queue_lengths)),
                "arrived_bits": float(np.sum(arrivals)),
                "served_bits": float(np.sum(served)),
                "dropped_bits": float(np.sum(dropped)),
            }
        )
    return {
        "mean_switching_time_seconds": float(
            np.mean([row["tau_sw"] for row in rows])
        ),
        "total_switching_energy_joules": float(
            np.sum([row["e_sw"] for row in rows])
        ),
        "mean_switching_energy_joules": float(
            np.mean([row["e_sw"] for row in rows])
        ),
        "mean_queue_bits": float(
            np.mean([row["queue_bits"] for row in rows])
        ),
        "maximum_user_queue_bits": float(
            np.max([row["max_user_queue_bits"] for row in rows])
        ),
        "total_arrived_bits": float(
            np.sum([row["arrived_bits"] for row in rows])
        ),
        "total_served_bits": float(
            np.sum([row["served_bits"] for row in rows])
        ),
        "total_dropped_bits": float(
            np.sum([row["dropped_bits"] for row in rows])
        ),
    }


def compact_update_row(result: dict[str, Any]) -> dict[str, Any]:
    worker = result["transaction_worker"]
    optimizer = worker["optimizer"]
    groups = {
        row["group"]: row
        for row in optimizer.get("grouped_parameter_deltas", [])
    }
    transitions = result["transition_rows"]
    protocol = _transition_protocol_metrics(result)
    solver = result["solver_advisory_audit"]
    return {
        "update": result["update"],
        "checkpoint": f"{int(result['update']):03d}",
        "checkpoint_path": result["checkpoint"],
        "global_steps": result["transition_steps"],
        "transition_hashes": result["transition_hashes"],
        "stay_count": int(sum(bool(row["stay"]) for row in transitions)),
        "move_count": int(sum(not bool(row["stay"]) for row in transitions)),
        "mean_rollout_reward": float(
            np.mean([row["reward"] for row in transitions])
        ),
        "mean_sensing_utility": float(
            np.mean([row["sensing_utility"] for row in transitions])
        ),
        "mean_communication_rate_bps": float(
            np.mean(
                [row["mean_communication_rate_bps"] for row in transitions]
            )
        ),
        "mean_fairness_deficit": float(
            np.mean(
                [
                    value
                    for row in transitions
                    for value in row["fairness_deficit_by_fast_interval"]
                ]
            )
        ),
        "mean_fairness_penalty": float(
            np.mean(
                [
                    value
                    for row in transitions
                    for value in row["fairness_penalty_by_fast_interval"]
                ]
            )
        ),
        "all_phase_mean_fairness_deficit": result["fairness_audit"][
            "fairness_deficit"
        ]["mean"],
        "all_phase_mean_fairness_penalty": result["fairness_audit"][
            "fairness_penalty"
        ]["mean"],
        "mean_element_displacement_m": float(
            np.mean([row["mean_element_displacement_m"] for row in transitions])
        ),
        "maximum_element_displacement_m": float(
            np.max([row["max_element_displacement_m"] for row in transitions])
        ),
        "mean_switching_time_seconds": protocol[
            "mean_switching_time_seconds"
        ],
        "total_switching_energy_joules": protocol[
            "total_switching_energy_joules"
        ],
        "mean_queue_bits": protocol["mean_queue_bits"],
        "maximum_user_queue_bits": protocol["maximum_user_queue_bits"],
        "total_arrived_bits": protocol["total_arrived_bits"],
        "total_served_bits": protocol["total_served_bits"],
        "total_dropped_bits": protocol["total_dropped_bits"],
        "actor_loss": optimizer["actor_loss"],
        "critic_loss": optimizer["critic_loss"],
        "entropy": optimizer["entropy"],
        "actor_gradient_norm": optimizer["actor_gradient_norm"],
        "critic_gradient_norm": optimizer["critic_gradient_norm"],
        "position_trunk_gradient_norm": optimizer[
            "position_trunk_gradient_norm"
        ],
        "duration_head_gradient_norm": optimizer[
            "duration_head_gradient_norm"
        ],
        "full_actor_relative_delta": groups.get("full_actor", {}).get(
            "relative_parameter_delta_l2"
        ),
        "full_critic_relative_delta": groups.get("full_critic", {}).get(
            "relative_parameter_delta_l2"
        ),
        "position_trunk_relative_delta": groups.get(
            "position_trunk", {}
        ).get("relative_parameter_delta_l2"),
        "rollout_mean_combined_kl": worker[
            "rollout_policy_critic_diagnostics"
        ]["mean_combined_active_head_kl_old_to_new"],
        "critic_pre_mse": worker["critic_calibration"]["pre_mse"],
        "critic_post_mse": worker["critic_calibration"]["post_mse"],
        "critic_post_to_pre_mse_ratio": worker["critic_calibration"][
            "post_to_pre_mse_ratio"
        ],
        "solver_gate_passed": result["solver_advisory_audit"][
            "all_checks_pass"
        ],
        "stage2_advisory_count": int(
            sum(row["advisory_count"] for row in transitions)
        ),
        "stage2_svd_count": solver["svd_count"],
        "stage2_retry_count": solver["stage2_retry_count"],
        "stage2_fallback_count": solver["stage2_fallback_count"],
        "stage2_invalid_candidate_count": solver["invalid_candidate_count"],
        "accepted_invalid_covariance_count": solver[
            "accepted_invalid_covariance_count"
        ],
        "on_policy_gate_passed": result["on_policy_integrity"][
            "all_checks_pass"
        ],
        "checkpoint_reload_passed": result["fresh_reload"][
            "all_checks_pass"
        ],
        "rollout_collection_seconds": result["runtime"][
            "rollout_collection_seconds"
        ],
        "post_evaluation_seconds": result["runtime"][
            "post_evaluation_seconds"
        ],
        "transaction_worker_seconds": worker["worker_wall_seconds"],
        "checkpoint_reload_seconds": result["fresh_reload"]["timings"][
            "checkpoint_reload_seconds"
        ],
    }


def compact_evaluation_row(result: dict[str, Any]) -> dict[str, Any]:
    policy = result["policy_summary"]
    physical = result["physical_summary"]
    state0 = result["state0_watch"]
    return {
        "checkpoint": result["checkpoint"],
        "endpoint_mean_kl": policy["endpoint_mean_kl"],
        "endpoint_max_kl": policy["endpoint_max_kl"],
        "stay_bit_change_count": policy["stay_bit_change_count"],
        "heldout_mean_reward_delta": physical["mean_reward_delta"],
        "heldout_worst_reward_delta": physical["worst_reward_delta"],
        "heldout_p10_reward_delta": physical["p10_reward_delta"],
        "improved_count": physical["improved_count"],
        "degraded_count": physical["degraded_count"],
        "unchanged_count": physical["unchanged_count"],
        "physical_validity": physical["all_physical_valid"],
        "queue_service_gate": physical["queue_service_gate"],
        "solver_safety_gate": physical["solver_safety_gate"],
        "state0_reward": state0["reward"],
        "state0_sensing_utility": state0["sensing_utility"],
        "state0_stay_probability": state0["stay_probability"],
        "state0_stay": state0["stay"],
        "evaluation_wall_seconds": result["evaluation_wall_seconds"],
        "gate_result": (
            result["gate_classification"]
            if result["gate_classification"] is not None
            else "PASS"
        ),
    }


def render_report(summary: dict[str, Any]) -> str:
    updates = summary.get("updates", [])
    latest_update = updates[-1] if updates else {}
    partial = summary.get("partial_batch_audit", {})
    terminal = summary.get("terminal_failure_audit", {})
    endpoint = summary.get("forensic_endpoint_policy_audit", {})
    frozen = summary.get("latest_frozen_panel", {})
    state0 = frozen.get("state0_watch", {})
    tests = summary.get("tests", {"status": "PENDING"})
    transition_proof = "\n".join(
        (
            f"- Update {row['update']}: steps `{row['global_steps']}`, "
            f"hashes `{row['transition_hashes']}`, stay/move "
            f"`{row['stay_count']}/{row['move_count']}`, on-policy "
            f"`{row['on_policy_gate_passed']}`."
        )
        for row in updates
    )
    if not transition_proof:
        transition_proof = "- No update was accepted."
    partial_proof = "\n".join(
        (
            f"- Step `{row['global_step']}`: "
            f"`{row['transition_hash']}`, package SHA-256 "
            f"`{row['package_sha256']}`."
        )
        for row in partial.get("package_audits", [])
    )
    if not partial_proof:
        partial_proof = "- No complete partial transition package exists."
    frozen_rows = "\n".join(
        (
            f"- State `{row['evaluation_state_id']}`: reward "
            f"`{row['reward']:.12g}`, sensing `{row['sensing_utility']:.12g}`, "
            f"rate `{row['mean_communication_rate_bps']:.12g}` bps, valid "
            f"`{row['evaluation_valid']}`."
        )
        for row in frozen.get("rows", [])
    )
    if not frozen_rows:
        frozen_rows = "- No frozen-panel result is available."
    return f"""# Identity-v8 Medium Pilot, Updates 11-20

## Result

- Classification: **{summary['primary_classification']}**
- Accepted updates: `{summary['accepted_updates']}`
- Attempted updates: `{summary['attempted_updates']}`
- Latest valid checkpoint: `{summary['latest_valid_checkpoint']}`
- Stop reason: {summary['stop_reason']}
- Partial unconsumed batch: `{summary['partial_unconsumed_batch_exists']}`.
- Resumable: `{summary['resumable']}`; resume update is
  `{summary['resume_update']}` and next unattempted update is
  `{summary['next_unattempted_update']}`.

## Source And Safety

- Source commit: `{SOURCE_COMMIT}`
- Source checkpoint: `{SOURCE_CHECKPOINT.resolve()}`
- Checkpoint 010 unchanged: `{summary['source_checkpoint_010_unchanged']}`
- Fresh closeout checkpoint-010 protection:
  `{summary.get('fresh_source_protection', {}).get('all_checks_pass')}`.
- Identity: `identity_zero_slack`, `mode_specific_v8`,
  `{diagnostic.EXPECTED_M4_HASH}`, realized-gap `v2`.
- Update 21 attempted: `{summary['update_21_attempted']}`

## Accepted Update Proof

{transition_proof}

- Checkpoint-011 independent reload:
  `{summary.get('latest_checkpoint_audit', {}).get('all_checks_pass')}`.
- One actor and one critic step:
  `{latest_update.get('checkpoint_reload_passed')}` persistence/reload gate,
  actor loss `{latest_update.get('actor_loss')}`, critic loss
  `{latest_update.get('critic_loss')}`, entropy
  `{latest_update.get('entropy')}`.
- Actor/critic/position-trunk relative deltas:
  `{latest_update.get('full_actor_relative_delta')}`,
  `{latest_update.get('full_critic_relative_delta')}`,
  `{latest_update.get('position_trunk_relative_delta')}`.
- Actor/critic/position-trunk gradients:
  `{latest_update.get('actor_gradient_norm')}`,
  `{latest_update.get('critic_gradient_norm')}`,
  `{latest_update.get('position_trunk_gradient_norm')}`.
- Duration-head gradient: `{latest_update.get('duration_head_gradient_norm')}`;
  rollout KL `{latest_update.get('rollout_mean_combined_kl')}`; critic MSE
  pre/post/ratio `{latest_update.get('critic_pre_mse')}` /
  `{latest_update.get('critic_post_mse')}` /
  `{latest_update.get('critic_post_to_pre_mse_ratio')}`.
- Mean reward/sensing/rate: `{latest_update.get('mean_rollout_reward')}` /
  `{latest_update.get('mean_sensing_utility')}` /
  `{latest_update.get('mean_communication_rate_bps')}` bps.

## Physical And Protocol

- Accepted Update 11 solver counts: SVD
  `{latest_update.get('stage2_svd_count')}`, retry
  `{latest_update.get('stage2_retry_count')}`, fallback
  `{latest_update.get('stage2_fallback_count')}`, invalid candidate
  `{latest_update.get('stage2_invalid_candidate_count')}`, accepted-invalid
  covariance `{latest_update.get('accepted_invalid_covariance_count')}`.
- Mean fairness deficit/penalty:
  `{latest_update.get('mean_fairness_deficit')}` /
  `{latest_update.get('mean_fairness_penalty')}` for rollout intervals;
  all audited rollout/frozen phases
  `{latest_update.get('all_phase_mean_fairness_deficit')}` /
  `{latest_update.get('all_phase_mean_fairness_penalty')}`.
- Mean/max element displacement:
  `{latest_update.get('mean_element_displacement_m')}` /
  `{latest_update.get('maximum_element_displacement_m')}` m.
- Mean switching time and total switching energy:
  `{latest_update.get('mean_switching_time_seconds')}` s /
  `{latest_update.get('total_switching_energy_joules')}` J.
- Queue mean/max-user bits:
  `{latest_update.get('mean_queue_bits')}` /
  `{latest_update.get('maximum_user_queue_bits')}`; arrived/served/dropped:
  `{latest_update.get('total_arrived_bits')}` /
  `{latest_update.get('total_served_bits')}` /
  `{latest_update.get('total_dropped_bits')}` bits.

## Update 12 Stop

- Three complete packages are preserved unconsumed; no GAE, optimizer
  transaction, checkpoint 012, discard, resample, or replacement occurred.
{partial_proof}
- Failed sampled action: transition index
  `{terminal.get('transition_index')}`, global step
  `{terminal.get('global_step')}`.
- Primary solver evidence: `{terminal.get('primary_solver_exception')}`.
- The unchanged built-in fallback was entered after the exception and was
  rejected as `{terminal.get('fallback_status')}` with minimum eigenvalue
  `{terminal.get('fallback_minimum_eigenvalue')}`. Counts are SVD
  `{terminal.get('svd_count')}`, retry `{terminal.get('retry_count')}`,
  fallback `{terminal.get('fallback_count')}`, invalid candidate
  `{terminal.get('invalid_candidate_count')}`, accepted-invalid covariance
  `{terminal.get('accepted_invalid_covariance_count')}`.
- The resulting null HBF utility tripped the hard gate. The pilot did not
  continue.

## Evaluation

- Scheduled evaluations reached: `{summary['evaluation_checkpoints_reached']}`.
  Checkpoints 012/014/016/018/020 were not reached, so no scheduled physical
  held-out mean, worst-state, lower-tail, or pilot-level gate result exists.
- A read-only closeout policy/projection audit at checkpoint 011 measured
  checkpoint-010-to-011 endpoint mean/max KL
  `{endpoint.get('endpoint_mean_kl')}` / `{endpoint.get('endpoint_max_kl')}`
  over the exact fixed 32-state panel. This is not a scheduled checkpoint-012
  gate and is not an accumulated adjacent KL.

### Frozen Panel

{frozen_rows}

- State 0 reward/sensing/rate:
  `{state0.get('reward')}` / `{state0.get('sensing_utility')}` /
  `{state0.get('mean_communication_rate_bps')}` bps.
- State 0 checkpoint-010 deltas for reward/sensing/rate:
  `{state0.get('reward_delta_from_checkpoint010')}` /
  `{state0.get('sensing_utility_delta_from_checkpoint010')}` /
  `{state0.get('communication_rate_delta_from_checkpoint010_bps')}` bps.
- State 0 stay probability/bit:
  `{state0.get('stay_probability')}` / `{state0.get('stay')}`; action and
  placement hashes `{state0.get('action_hash')}` /
  `{state0.get('placement_hash')}`.
- State 0 raw target L2/max-absolute drift from checkpoint 010:
  `{state0.get('raw_target_displacement_l2_normalized')}` /
  `{state0.get('raw_target_max_abs_displacement_normalized')}` normalized;
  placement hash changed
  `{state0.get('placement_hash_changed_from_checkpoint010')}`.

## Schedule And Runtime

- Four fresh on-policy transitions per accepted update.
- One critic step followed by one actor step per accepted update.
- Endpoint KL is checkpoint-010-to-current over the fixed 32-state panel;
  adjacent KL values are not accumulated for the gate.
- Wall usage: `{summary['wall_time_usage_seconds']:.3f}` seconds.
- Remaining budget: `{summary['remaining_wall_seconds']:.3f}` seconds.
- Update 11 rollout/post-evaluation/transaction/reload time:
  `{latest_update.get('rollout_collection_seconds')}` /
  `{latest_update.get('post_evaluation_seconds')}` /
  `{latest_update.get('transaction_worker_seconds')}` /
  `{latest_update.get('checkpoint_reload_seconds')}` seconds.
- Stop was numerical/safety-driven, not budget-driven.

## Tests

- Focused cadence:
  `{json.dumps(summary.get('focused_test_summary', {}), sort_keys=True)}`.
- Closeout focused validation:
  `{json.dumps(tests.get('closeout_focused_validation', {}), sort_keys=True)}`.
- Full suite:
  `{tests.get('collected')}` collected, `{tests.get('passed')}` passed,
  `{tests.get('failed')}` failed, `{tests.get('errors')}` errors,
  `{tests.get('skipped')}` skipped, `{tests.get('xfailed')}` xfailed,
  `{tests.get('warnings')}` warnings.
- `git diff --check`:
  `{summary.get('git_diff_check_passed', 'PENDING')}`.

## Limitations

This controlled medium pilot does not establish convergence or policy
superiority. The scheduled eight-state physical endpoint evaluation was not
reached, and the preserved failed-action artifact is diagnostic evidence, not
an accepted transition. Source optimizer identity is bound through the exact
checkpoint files and expected-identity audit; the replay packages do not
duplicate semantic optimizer hashes as standalone fields.
"""


def write_reports(
    summary: dict[str, Any],
    manifest: dict[str, Any],
    update_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
) -> None:
    source_rows: list[dict[str, Any]] = []
    with SOURCE_TREND.open("r", encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    trend_rows = [*source_rows, *update_rows]
    atomic_write_json(REPORTS["summary"], summary)
    atomic_write_text(REPORTS["markdown"], render_report(summary))
    write_csv(REPORTS["updates"], update_rows)
    evaluation_report_rows = evaluation_rows or [
        {
            "checkpoint": "NOT_REACHED",
            "status": (
                "Checkpoint 012 was not accepted; no scheduled evaluation ran"
            ),
        }
    ]
    write_csv(REPORTS["evaluations"], evaluation_report_rows)
    write_csv(REPORTS["trend"], trend_rows)
    tracked_manifest = copy.deepcopy(manifest)
    tracked_manifest.pop("pilot_started_epoch_seconds", None)
    atomic_write_json(REPORTS["manifest"], tracked_manifest)


def finalize_test_results(test_results_path: Path) -> None:
    tests = _json(test_results_path)
    summary = _json(REPORTS["summary"])
    summary["tests"] = tests
    atomic_write_json(REPORTS["summary"], summary)
    atomic_write_text(REPORTS["markdown"], render_report(summary))


def _compact_frozen_panel(
    update_result: dict[str, Any],
) -> dict[str, Any]:
    baseline_rows = {
        int(row["evaluation_state_id"]): row
        for row in _json(SOURCE_RELOAD_EVIDENCE)["post_update_frozen_rows"]
    }
    adjacent_rows = {
        int(row["state_id"]): row
        for row in update_result["adjacent_frozen_policy_diagnostics"]["rows"]
    }
    rows = []
    for source in update_result["post_update_frozen_rows"]:
        state_id = int(source["evaluation_state_id"])
        baseline = baseline_rows[state_id]
        adjacent = adjacent_rows[state_id]
        policy = source["policy_distribution_parameters"]
        action = source["deterministic_policy_action"]
        rows.append(
            {
                "evaluation_state_id": state_id,
                "observation_hash": source["observation_hash"],
                "reward": float(source["final_reward"]),
                "reward_checkpoint010": float(baseline["final_reward"]),
                "reward_delta_from_checkpoint010": float(
                    source["final_reward"] - baseline["final_reward"]
                ),
                "sensing_utility": float(source["sensing_utility"]),
                "sensing_utility_checkpoint010": float(
                    baseline["sensing_utility"]
                ),
                "sensing_utility_delta_from_checkpoint010": float(
                    source["sensing_utility"] - baseline["sensing_utility"]
                ),
                "mean_communication_rate_bps": float(
                    source["mean_communication_rate_bps"]
                ),
                "communication_rate_checkpoint010_bps": float(
                    baseline["mean_communication_rate_bps"]
                ),
                "communication_rate_delta_from_checkpoint010_bps": float(
                    source["mean_communication_rate_bps"]
                    - baseline["mean_communication_rate_bps"]
                ),
                "stay_probability": float(policy["stay_probability"]),
                "stay_probability_checkpoint010": float(
                    adjacent["stay_probability_before"]
                ),
                "stay": bool(action["stay"]),
                "action_hash": source["deterministic_policy_action_hash"],
                "action_hash_checkpoint010": baseline[
                    "deterministic_policy_action_hash"
                ],
                "placement_hash": source["projected_placement_hash"],
                "placement_hash_checkpoint010": baseline[
                    "projected_placement_hash"
                ],
                "placement_hash_changed_from_checkpoint010": (
                    source["projected_placement_hash"]
                    != baseline["projected_placement_hash"]
                ),
                "raw_target_displacement_l2_normalized": float(
                    adjacent["deterministic_target_delta_l2"]
                ),
                "raw_target_max_abs_displacement_normalized": float(
                    adjacent["deterministic_target_delta_max_abs"]
                ),
                "mean_element_displacement_m": float(
                    source["mean_element_displacement_m"]
                ),
                "maximum_element_displacement_m": float(
                    source["max_element_displacement_m"]
                ),
                "q_abs_by_target_by_interval": source[
                    "q_abs_by_target_by_interval"
                ],
                "q_rel_by_target_by_interval": source[
                    "q_rel_by_target_by_interval"
                ],
                "fairness_deficit_by_interval": source[
                    "fairness_deficit_by_interval"
                ],
                "fairness_penalty_by_interval": source[
                    "fairness_penalty_by_interval"
                ],
                "invalid_log2_warning_count": int(
                    source["invalid_log2_warning_count"]
                ),
                "evaluation_valid": bool(source["evaluation_valid"]),
                "identity_v8": bool(
                    source["identity_v8_interval_gate"]["all_checks_pass"]
                ),
            }
        )
    state0 = next(row for row in rows if row["evaluation_state_id"] == 0)
    return {
        "panel_order": [row["evaluation_state_id"] for row in rows],
        "rows": rows,
        "state0_watch": state0,
        "all_valid": all(
            row["evaluation_valid"] and row["identity_v8"] for row in rows
        ),
    }


def finalize_early_stop(
    run_dir: Path,
    test_results_path: Path,
) -> dict[str, Any]:
    configure_engine()
    run_dir = run_dir.resolve()
    tests = _json(test_results_path)
    if any(
        int(tests.get(key, -1)) != expected
        for key, expected in (
            ("collected", 637),
            ("passed", 633),
            ("failed", 0),
            ("errors", 0),
            ("skipped", 4),
            ("xfailed", 0),
            ("warnings", 3),
        )
    ):
        raise RuntimeError("full-suite result does not match observed JUnit run")

    manifest = _json(run_dir / "pilot_manifest.json")
    original_summary = _json(run_dir / "pilot_summary.json")
    update_result = _json(
        run_dir / "update_011/accepted_update_result.json"
    )
    checkpoint_011 = Path(update_result["checkpoint"]).resolve()
    expected_011_path = (
        run_dir / "update_011/checkpoint_011_expected_identity.json"
    )
    expected_011 = _json(expected_011_path)

    source_current = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    source_audit = source_checkpoint_audit()
    source_protection_checks = {
        "pilot_before_equals_after": fingerprints_match(
            original_summary["source_checkpoint_before"],
            original_summary["source_checkpoint_after"],
        ),
        "pilot_before_equals_fresh_closeout": fingerprints_match(
            original_summary["source_checkpoint_before"],
            source_current,
        ),
        "fresh_checkpoint_audit_passed": source_audit["all_checks_pass"],
    }
    fresh_source_protection = {
        "pilot_before": original_summary["source_checkpoint_before"],
        "pilot_after": original_summary["source_checkpoint_after"],
        "fresh_closeout": source_current,
        "checks": source_protection_checks,
        "all_checks_pass": all(source_protection_checks.values()),
    }

    checkpoint_011_before = checkpoint_fingerprint(checkpoint_011)
    components_011 = engine.load_components(checkpoint_011)
    checkpoint_011_audit = engine.audit_checkpoint(
        checkpoint_011,
        11,
        expected_011,
        components_011[-1],
    )
    checkpoint_011_after = checkpoint_fingerprint(checkpoint_011)
    checkpoint_011_unchanged = fingerprints_match(
        checkpoint_011_before,
        checkpoint_011_after,
    )
    latest_checkpoint_audit = {
        **checkpoint_011_audit,
        "before": checkpoint_011_before,
        "after": checkpoint_011_after,
        "unchanged_during_closeout": checkpoint_011_unchanged,
        "all_checks_pass": (
            checkpoint_011_audit["all_checks_pass"]
            and checkpoint_011_unchanged
        ),
    }

    historical_hashes, historical_manifest = collect_prior_transition_hashes()
    accepted_hashes = set(update_result["transition_hashes"])
    partial_audit = audit_partial_unconsumed_batch(
        run_dir,
        12,
        checkpoint_011,
        expected_011,
        historical_hashes | accepted_hashes,
    )
    terminal_audit = audit_terminal_failure(run_dir, 12)

    source_bundle = load_bundle(
        SOURCE_CHECKPOINT,
        _json(SOURCE_EXPECTED_IDENTITY),
        10,
    )
    heldout_manifest, _records, observations = restore_heldout_states(
        source_bundle["config"],
        source_bundle["encoder"],
    )
    policy_baseline = cached_policy_baseline()
    baseline_audit = verify_policy_baseline(
        source_bundle,
        observations,
        policy_baseline,
    )
    current_bundle = load_bundle(checkpoint_011, expected_011, 11)
    source_endpoint_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    current_endpoint_before = checkpoint_fingerprint(checkpoint_011)
    endpoint_rows, endpoint_summary = endpoint_policy_evaluation(
        current_bundle,
        observations,
        policy_baseline,
    )
    source_endpoint_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    current_endpoint_after = checkpoint_fingerprint(checkpoint_011)
    endpoint_checks = {
        "manifest_exact": (
            heldout_manifest["manifest_hash"]
            == _json(HELDOUT_MANIFEST)["manifest_hash"]
        ),
        "baseline_exact": baseline_audit["all_checks_pass"],
        "exact_32_states": len(endpoint_rows) == 32,
        "all_values_finite": all(
            np.isfinite(
                [
                    row["endpoint_position_kl"],
                    row["endpoint_stay_kl"],
                    row["endpoint_combined_kl"],
                ]
            ).all()
            for row in endpoint_rows
        ),
        "source_checkpoint_unmutated": fingerprints_match(
            source_endpoint_before,
            source_endpoint_after,
        ),
        "checkpoint_011_unmutated": fingerprints_match(
            current_endpoint_before,
            current_endpoint_after,
        ),
    }
    endpoint_audit = {
        **endpoint_summary,
        "evaluation_kind": (
            "read_only_closeout_policy_projection_not_scheduled_physical_gate"
        ),
        "checkpoint": 11,
        "baseline_checkpoint": 10,
        "heldout_manifest_hash": heldout_manifest["manifest_hash"],
        "state_count": len(endpoint_rows),
        "rows_semantic_hash": semantic_value_sha256(endpoint_rows),
        "checks": endpoint_checks,
        "all_checks_pass": all(endpoint_checks.values()),
    }

    closeout_checks = {
        "classification_exact": (
            original_summary["primary_classification"]
            == "FAIL_NUMERICAL_OR_SAFETY"
        ),
        "accepted_updates_exact": manifest["accepted_updates"] == [11],
        "attempted_updates_exact": manifest["attempted_updates"] == [11, 12],
        "update_011_passed": update_result["all_checks_pass"] is True,
        "source_protected": fresh_source_protection["all_checks_pass"],
        "checkpoint_011_valid": latest_checkpoint_audit["all_checks_pass"],
        "partial_batch_exact": partial_audit["all_checks_pass"],
        "terminal_failure_exact": terminal_audit["all_checks_pass"],
        "endpoint_policy_audit_exact": endpoint_audit["all_checks_pass"],
        "no_checkpoint_012": not (
            run_dir / "update_012/checkpoint_012"
        ).exists(),
        "no_update_21": not (run_dir / "update_021").exists(),
        "full_tests_pass": (
            tests["failed"] == 0 and tests["errors"] == 0
        ),
    }
    if not all(closeout_checks.values()):
        failed = [key for key, passed in closeout_checks.items() if not passed]
        raise RuntimeError(f"closeout audit failed: {failed}")

    manifest.update(
        {
            "primary_classification": "FAIL_NUMERICAL_OR_SAFETY",
            "last_accepted_update": 11,
            "latest_valid_checkpoint": str(checkpoint_011),
            "incomplete_update": 12,
            "partial_unconsumed_batch_exists": True,
            "partial_unconsumed_batch_audit": partial_audit,
            "terminal_failure_audit": terminal_audit,
            "resumable": False,
            "resume_update": None,
            "next_unattempted_update": 12,
            "pending_evaluation_checkpoint": None,
            "update_21_attempted": False,
            "closeout_checks": closeout_checks,
            "full_test_results": tests,
        }
    )
    atomic_write_json(run_dir / "pilot_manifest.json", manifest)

    update_rows = [compact_update_row(update_result)]
    focused_results = manifest.get("focused_test_results", [])
    focused_test_summary = {
        "runs": len(focused_results),
        "collected": int(
            sum(row.get("collected", 0) for row in focused_results)
        ),
        "passed": int(sum(row.get("passed", 0) for row in focused_results)),
        "failed": int(sum(row.get("failed", 0) for row in focused_results)),
        "errors": int(sum(row.get("errors", 0) for row in focused_results)),
        "skipped": int(sum(row.get("skipped", 0) for row in focused_results)),
        "all_passed": all(
            row.get("passed_gate", False) for row in focused_results
        ),
    }
    compact_failure = {
        key: original_summary["failure"].get(key)
        for key in (
            "stage",
            "classification",
            "reason",
            "partial_unconsumed_batch_exists",
            "partial_package_paths",
            "incomplete_batch_consumed",
            "failed_action_discarded",
            "replacement_action_collected",
        )
    }
    compact_source_audit = {
        "checkpoint": source_audit["checkpoint"],
        "file_hashes": source_audit["audit"]["file_hashes"],
        "training_hashes": source_audit["audit"]["training_hashes"],
        "environment_snapshot_semantic_hashes": source_audit["audit"][
            "environment_snapshot_semantic_hashes"
        ],
        "runtime_identity": source_audit["audit"]["runtime_identity"],
        "checks": source_audit["checks"],
        "checkpoint_checks": source_audit["audit"]["checks"],
        "all_checks_pass": source_audit["all_checks_pass"],
    }
    summary = {
        **original_summary,
        "source_checkpoint_audit": compact_source_audit,
        "source_checkpoint_after": source_current,
        "source_checkpoint_010_unchanged": True,
        "fresh_source_protection": fresh_source_protection,
        "accepted_updates": [11],
        "attempted_updates": [11, 12],
        "latest_valid_checkpoint": str(checkpoint_011),
        "last_valid_update": 11,
        "updates": update_rows,
        "evaluation_checkpoints_reached": [],
        "evaluations": [],
        "scheduled_evaluations_not_reached": [12, 14, 16, 18, 20],
        "forensic_endpoint_policy_audit": endpoint_audit,
        "latest_frozen_panel": _compact_frozen_panel(update_result),
        "latest_checkpoint_audit": latest_checkpoint_audit,
        "partial_unconsumed_batch_exists": True,
        "partial_batch_audit": partial_audit,
        "terminal_failure_audit": terminal_audit,
        "historical_transition_hash_audit": {
            "historical_helper_sources": historical_manifest[
                "historical_helper_sources"
            ],
            "exact_scanned_source_count": len(
                historical_manifest["exact_scanned_sources"]
            ),
            "exact_scanned_sources_semantic_hash": semantic_value_sha256(
                historical_manifest["exact_scanned_sources"]
            ),
            "prior_hash_count": historical_manifest["prior_hash_count"],
            "accepted_update_011_hashes_added": sorted(accepted_hashes),
        },
        "resumable": False,
        "resume_update": None,
        "next_unattempted_update": 12,
        "pending_evaluation_checkpoint": None,
        "failure": compact_failure,
        "focused_test_summary": focused_test_summary,
        "tests": tests,
        "closeout_checks": closeout_checks,
        "git_diff_check_passed": False,
        "update_21_attempted": False,
        "convergence_claimed": False,
        "policy_superiority_claimed": False,
    }
    write_reports(summary, manifest, update_rows, [])
    atomic_write_json(run_dir / "pilot_summary.json", summary)
    atomic_write_json(run_dir / "closeout_audit.json", {
        "schema_version": "identity_stage2_medium_pilot_closeout_v1",
        "source_protection": fresh_source_protection,
        "latest_checkpoint_audit": latest_checkpoint_audit,
        "partial_batch_audit": partial_audit,
        "terminal_failure_audit": terminal_audit,
        "endpoint_policy_audit": endpoint_audit,
        "closeout_checks": closeout_checks,
        "all_checks_pass": all(closeout_checks.values()),
    })
    return summary


def record_git_diff_check_passed(run_dir: Path) -> None:
    summary = _json(REPORTS["summary"])
    summary["git_diff_check_passed"] = True
    atomic_write_json(REPORTS["summary"], summary)
    atomic_write_text(REPORTS["markdown"], render_report(summary))
    run_summary_path = run_dir.resolve() / "pilot_summary.json"
    run_summary = _json(run_summary_path)
    run_summary["git_diff_check_passed"] = True
    atomic_write_json(run_summary_path, run_summary)


def classify_exception(exc: Exception) -> str:
    prefix = str(exc).split(":", 1)[0]
    if prefix in PRIMARY_CLASSIFICATIONS:
        return prefix
    if "checkpoint" in str(exc).lower():
        return "FAIL_CHECKPOINT_PROVENANCE"
    return "FAIL_NUMERICAL_OR_SAFETY"


def run_controller(args: argparse.Namespace) -> None:
    configure_engine()
    run_dir = args.run_dir.resolve()
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
        manifest = new_manifest(run_dir)
        save_manifest(run_dir, manifest)
    else:
        manifest = _json(run_dir / "pilot_manifest.json")
        if not manifest.get("resumable", False):
            raise RuntimeError("pilot manifest is not resumable")
        if manifest.get("partial_unconsumed_batch_exists", False):
            raise RuntimeError(
                "partial unconsumed batch requires exact continuation; "
                "restart is forbidden"
            )
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "pilot did not reach guarded completion"
    failure: dict[str, Any] = {}
    stage = "git_preflight"
    update_results: list[dict[str, Any]] = []
    evaluation_results: list[dict[str, Any]] = []
    source_audit: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    git_audit: dict[str, Any] = {}
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    try:
        git_audit = git_preflight(args.verified_remote_source_hash)
        atomic_write_json(run_dir / "git_preflight.json", git_audit)
        if not git_audit["all_checks_pass"]:
            raise RuntimeError("FAIL_GIT_PREFLIGHT: preflight")

        stage = "source_checkpoint"
        source_audit = source_checkpoint_audit()
        serializable_source_audit = {
            key: value
            for key, value in source_audit.items()
            if key != "components"
        }
        atomic_write_json(
            run_dir / "checkpoint_010_source_audit.json",
            serializable_source_audit,
        )
        if not source_audit["all_checks_pass"]:
            raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: checkpoint 010")
        cache = source_cached_panel()
        atomic_write_json(
            run_dir / "checkpoint_010_cached_panel_audit.json",
            {"checks": cache["checks"], "all_checks_pass": True},
        )
        baseline_snapshots = cache["baseline_snapshots"]

        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "core/solver_advisory.py",
                "solvers/fd_reduced_sdp.py",
                "envs/protocol_env.py",
                "diagnostics/identity_stage2_minipilot_008_010.py",
                "diagnostics/policy_projection_diagnostic_007_010.py",
                "diagnostics/identity_stage2_medium_pilot_011_020.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json", source_identity
        )
        prior_hashes, prior_manifest = collect_prior_transition_hashes()
        atomic_write_json(
            run_dir / "historical_transition_hash_manifest.json",
            prior_manifest,
        )

        (
            current_checkpoint,
            current_expected,
            current_cache,
            transition_hashes_by_update,
            update_results,
        ) = load_resume_state(run_dir, manifest)
        prior_hashes.update(
            transition_hash
            for values in transition_hashes_by_update.values()
            for transition_hash in values
        )

        source_bundle = load_bundle(
            SOURCE_CHECKPOINT,
            _json(SOURCE_EXPECTED_IDENTITY),
            10,
        )
        source_bundle["source_fingerprint"] = source_before
        (
            heldout_manifest,
            heldout_records,
            heldout_observations,
        ) = restore_heldout_states(
            source_bundle["config"], source_bundle["encoder"]
        )
        if (
            heldout_manifest["manifest_hash"]
            != _json(HELDOUT_MANIFEST)["manifest_hash"]
        ):
            raise RuntimeError(
                "FAIL_EVALUATION_PROVENANCE: held-out manifest"
            )
        policy_baseline = cached_policy_baseline()
        policy_baseline_audit = verify_policy_baseline(
            source_bundle,
            heldout_observations,
            policy_baseline,
        )
        physical_baseline = cached_physical_baseline()
        physical_baseline_audit = verify_physical_baseline(
            heldout_manifest, physical_baseline
        )
        if not physical_baseline_audit["all_checks_pass"]:
            raise RuntimeError(
                "FAIL_EVALUATION_PROVENANCE: physical baseline"
            )
        atomic_write_json(
            run_dir / "evaluation_baseline_audit.json",
            {
                "heldout_manifest_hash": heldout_manifest["manifest_hash"],
                "heldout_manifest_sha256": _sha256(HELDOUT_MANIFEST),
                "policy_baseline": policy_baseline_audit,
                "physical_baseline": physical_baseline_audit,
                "all_checks_pass": True,
            },
        )

        completed = set(int(value) for value in manifest["accepted_updates"])
        for update in UPDATES:
            if update in completed:
                evaluation_path = (
                    run_dir / f"evaluation_{update:03d}/evaluation_result.json"
                )
                if evaluation_path.is_file():
                    evaluation_results.append(_json(evaluation_path))
                continue
            if remaining_budget(manifest) < UPDATE_RESERVE_SECONDS:
                classification = "EARLY_STOP_RUNTIME_BUDGET"
                stop_reason = (
                    f"less than 90 minutes remain before Update {update}"
                )
                manifest["resume_update"] = None
                manifest["next_unattempted_update"] = update
                manifest["resumable"] = False
                break
            stage = f"update_{update:03d}"
            manifest["attempted_updates"].append(update)
            manifest["incomplete_update"] = update
            save_manifest(run_dir, manifest)
            result = engine.run_one_update(
                update=update,
                run_dir=run_dir,
                source_checkpoint=current_checkpoint,
                source_expected=current_expected,
                cached_panel=current_cache,
                source_identity=source_identity,
                historical_hashes=prior_hashes,
                transition_hashes_by_update=transition_hashes_by_update,
                baseline_snapshots=baseline_snapshots,
                recorder=recorder,
                worker_module=WORKER_MODULE,
            )
            atomic_write_json(
                run_dir
                / f"update_{update:03d}/accepted_update_result.json",
                result,
            )
            update_results.append(result)
            transition_hashes_by_update[update] = list(
                result["transition_hashes"]
            )
            prior_hashes.update(result["transition_hashes"])
            current_checkpoint = Path(result["checkpoint"]).resolve()
            current_expected = result["expected_identity"]
            current_cache = result["next_cached_panel"]
            manifest["accepted_updates"].append(update)
            manifest["last_accepted_update"] = update
            manifest["latest_valid_checkpoint"] = str(current_checkpoint)
            manifest["transition_hashes"][str(update)] = result[
                "transition_hashes"
            ]
            manifest["checkpoint_hashes"][str(update)] = result[
                "transaction_worker"
            ]["checkpoint_file_hashes"]
            manifest["incomplete_update"] = None
            manifest["resume_update"] = update + 1
            manifest["next_unattempted_update"] = update + 1
            focused = run_focused_tests(run_dir, f"update_{update:03d}")
            manifest["focused_test_results"].append(focused)
            save_manifest(run_dir, manifest)

            if update in EVALUATION_UPDATES:
                if remaining_budget(manifest) < EVALUATION_RESERVE_SECONDS:
                    classification = "EARLY_STOP_RUNTIME_BUDGET"
                    stop_reason = (
                        "less than 120 minutes remain before scheduled "
                        f"checkpoint {update:03d} evaluation"
                    )
                    manifest["resume_update"] = None
                    manifest["next_unattempted_update"] = update + 1
                    manifest["pending_evaluation_checkpoint"] = update
                    manifest["resumable"] = False
                    break
                stage = f"evaluation_{update:03d}"
                evaluation = run_periodic_evaluation(
                    run_dir,
                    result,
                    current_checkpoint,
                    current_expected,
                    source_bundle,
                    heldout_manifest,
                    heldout_records,
                    heldout_observations,
                    policy_baseline,
                    physical_baseline,
                )
                evaluation_results.append(evaluation)
                manifest["evaluation_gate_results"][str(update)] = {
                    "gate_checks": evaluation["gate_checks"],
                    "classification": evaluation["gate_classification"],
                    "all_checks_pass": evaluation["all_checks_pass"],
                }
                manifest["pending_evaluation_checkpoint"] = None
                focused = run_focused_tests(
                    run_dir, f"evaluation_{update:03d}"
                )
                manifest["focused_test_results"].append(focused)
                save_manifest(run_dir, manifest)
                if not evaluation["all_checks_pass"]:
                    classification = str(evaluation["gate_classification"])
                    stop_reason = (
                        f"periodic checkpoint {update:03d} gate failed"
                    )
                    manifest["resumable"] = False
                    break
        else:
            classification = "PASS_IDENTITY_MEDIUM_PILOT_011_020"
            stop_reason = (
                "Updates 11-20 and all scheduled evaluation gates passed"
            )
            manifest["resumable"] = False
            manifest["resume_update"] = None
            manifest["next_unattempted_update"] = None

        if classification == "FAIL_NUMERICAL_OR_SAFETY":
            classification = "EARLY_STOP_RUNTIME_BUDGET"
            stop_reason = "pilot loop ended before terminal classification"
    except Exception as exc:
        classification = classify_exception(exc)
        stop_reason = f"{type(exc).__name__}: {exc}"
        incomplete_update = manifest.get("incomplete_update")
        update_dir = (
            run_dir / f"update_{int(incomplete_update):03d}"
            if incomplete_update is not None
            else None
        )
        partial_packages = (
            sorted((update_dir / "transition_packages").glob("*.pkl"))
            if update_dir is not None
            and (update_dir / "transition_packages").is_dir()
            else []
        )
        manifest["partial_unconsumed_batch_exists"] = bool(partial_packages)
        manifest["resumable"] = not bool(partial_packages)
        failure = {
            "stage": stage,
            "classification": classification,
            "reason": stop_reason,
            "traceback": traceback.format_exc(),
            "partial_unconsumed_batch_exists": bool(partial_packages),
            "partial_package_paths": [
                str(path.resolve()) for path in partial_packages
            ],
            "incomplete_batch_consumed": False,
            "failed_action_discarded": False,
            "replacement_action_collected": False,
        }
        atomic_write_json(run_dir / "failure.json", failure)
    finally:
        recorder.restore()
        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        source_unchanged = fingerprints_match(source_before, source_after)
        if not source_unchanged:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            stop_reason = "checkpoint 010 changed during pilot"
            manifest["resumable"] = False
        manifest["primary_classification"] = classification
        manifest["stop_reason"] = stop_reason
        manifest["source_checkpoint_010_unchanged"] = source_unchanged
        manifest["update_21_attempted"] = False
        save_manifest(run_dir, manifest)
        update_rows = [compact_update_row(row) for row in update_results]
        evaluation_rows = [
            compact_evaluation_row(row) for row in evaluation_results
        ]
        summary = {
            "schema_version": "identity_stage2_medium_pilot_011_020_v1",
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "source_commit": SOURCE_COMMIT,
            "source_branch": SOURCE_BRANCH,
            "output_branch": OUTPUT_BRANCH,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_before": source_before,
            "source_checkpoint_after": source_after,
            "source_checkpoint_010_unchanged": source_unchanged,
            "source_checkpoint_audit": {
                key: value
                for key, value in source_audit.items()
                if key != "components"
            },
            "git_preflight": git_audit,
            "implementation_identity": (
                compact_source_identity(source_identity)
                if source_identity
                else {}
            ),
            "attempted_updates": manifest["attempted_updates"],
            "accepted_updates": manifest["accepted_updates"],
            "latest_valid_checkpoint": manifest[
                "latest_valid_checkpoint"
            ],
            "last_valid_update": manifest["last_accepted_update"],
            "updates": update_rows,
            "evaluation_checkpoints_reached": [
                row["checkpoint"] for row in evaluation_rows
            ],
            "evaluations": evaluation_rows,
            "wall_time_usage_seconds": manifest["wall_time_usage_seconds"],
            "remaining_wall_seconds": manifest["remaining_wall_seconds"],
            "wall_budget_seconds": WALL_BUDGET_SECONDS,
            "partial_unconsumed_batch_exists": manifest[
                "partial_unconsumed_batch_exists"
            ],
            "resumable": manifest["resumable"],
            "resume_update": manifest["resume_update"],
            "next_unattempted_update": manifest[
                "next_unattempted_update"
            ],
            "pending_evaluation_checkpoint": manifest[
                "pending_evaluation_checkpoint"
            ],
            "failure": failure,
            "tests": {"status": "PENDING_FINAL_VALIDATION"},
            "update_21_attempted": False,
            "convergence_claimed": False,
            "policy_superiority_claimed": False,
            "limitations": [
                "The fixed eight-state physical panel is not a significance test.",
                "The medium pilot does not establish convergence or policy superiority.",
            ],
        }
        write_reports(summary, manifest, update_rows, evaluation_rows)
        atomic_write_json(run_dir / "pilot_summary.json", summary)
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "accepted_updates": manifest["accepted_updates"],
                    "latest_valid_checkpoint": manifest[
                        "latest_valid_checkpoint"
                    ],
                    "evaluation_checkpoints_reached": summary[
                        "evaluation_checkpoints_reached"
                    ],
                    "remaining_wall_seconds": manifest[
                        "remaining_wall_seconds"
                    ],
                    "resumable": manifest["resumable"],
                    "resume_update": manifest["resume_update"],
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification.startswith("FAIL_"):
            raise SystemExit(1)


def main() -> None:
    args = parse_args()
    configure_engine()
    if args.mode == "transaction":
        engine.run_transaction_worker(args)
    elif args.mode == "reload":
        engine.run_reload_worker(args)
    elif args.mode == "finalize-tests":
        if args.test_results is None:
            raise ValueError("--test-results is required")
        finalize_test_results(args.test_results.resolve())
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
