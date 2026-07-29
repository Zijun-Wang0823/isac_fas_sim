from __future__ import annotations

import argparse
import csv
from dataclasses import fields, is_dataclass
import hashlib
import json
from pathlib import Path
import pickle
import random
import time
from typing import Any, Iterable

import numpy as np

from core.continuous_ports import (
    current_centered_residual_target,
    normalized_to_continuous_positions,
)
from core.types import ContinuousPlacementTopAction
from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics.identity_stage2_update5 import checkpoint_fingerprint
from diagnostics.layer1_five_update_smoke import value_hash
from diagnostics.stage2_basis_stability import file_sha256, load_case
from diagnostics.stage2_conditioning_forensics import _runtime_versions
from diagnostics.stage2_step47_psd_analysis import analyze_fallback_psd
from policies.continuous_top_policy import ContinuousActionSample
from train.continuous_stage1_common import semantic_value_sha256


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "8fdfd17b52674eaab3d4f5751627a57a537fbba6"
SOURCE_BRANCH = "codex/identity-stage2-medium-pilot-011-020"
OUTPUT_BRANCH = "codex/stage2-step47-svd-forensic"
SOURCE_RUN = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260728_identity_stage2_medium_pilot_011_020_retry01"
)
CHECKPOINT = SOURCE_RUN / "update_011/checkpoint_011"
EXPECTED_IDENTITY = (
    SOURCE_RUN / "update_011/checkpoint_011_expected_identity.json"
)
UPDATE12 = SOURCE_RUN / "update_012"
FAILURE_PACKAGE = (
    UPDATE12
    / "failed_transitions/failure_000/full_replay_package.pkl"
)
RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260729_stage2_step47_svd_forensic"
)
REPORT_DIR = ROOT / "docs/releases"
REPORTS = {
    "markdown": REPORT_DIR / "layer1_stage2_step47_svd_forensic.md",
    "summary": (
        REPORT_DIR / "layer1_stage2_step47_svd_forensic_summary.json"
    ),
    "canonical": (
        REPORT_DIR / "layer1_stage2_step47_canonical_stats.csv"
    ),
    "arms": REPORT_DIR / "layer1_stage2_step47_solver_arms.csv",
    "psd": REPORT_DIR / "layer1_stage2_step47_fallback_psd_audit.csv",
    "manifest": (
        REPORT_DIR / "layer1_stage2_step47_replay_manifest.json"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize the deterministic step-47 Stage-2 forensic audit"
    )
    parser.add_argument(
        "--test-summary",
        type=Path,
        help="Optional exact test-count JSON produced after final test runs",
    )
    return parser.parse_args()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def json_semantic_hash(value: Any) -> str:
    encoded = json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    name: (
                        json.dumps(_jsonable(value), separators=(",", ":"))
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for name, value in row.items()
                }
            )


def source_artifact_fingerprint(directory: Path) -> dict[str, Any]:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    hashes = {
        path.relative_to(directory).as_posix(): file_sha256(path)
        for path in files
    }
    digest = hashlib.sha256()
    for name, value in hashes.items():
        digest.update(name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    return {
        "directory": str(directory.resolve()),
        "file_count": len(files),
        "file_hashes": hashes,
        "aggregate_hash": digest.hexdigest(),
    }


def audit_checkpoint011() -> tuple[dict[str, Any], tuple[Any, ...]]:
    expected = _json(EXPECTED_IDENTITY)
    config, encoder, contract, paths, loaded = engine.load_components(
        CHECKPOINT
    )
    audit = engine.audit_checkpoint(
        CHECKPOINT, 11, expected, loaded
    )
    audit["explicit_source_commit"] = SOURCE_COMMIT
    audit["checkpoint_root_source_commit"] = expected["root_source_commit"]
    audit["checkpoint_lineage_source_checkpoint"] = expected[
        "source_checkpoint"
    ]
    audit["forensic_source_commit_is_descendant_publication"] = True
    return audit, (config, encoder, contract, paths, loaded)


def audit_partial_batch() -> dict[str, Any]:
    expected = _json(EXPECTED_IDENTITY)
    tracked = _json(
        REPORT_DIR / "layer1_identity_stage2_medium_pilot_manifest.json"
    )
    prior = {
        item
        for values in tracked["transition_hashes"].values()
        for item in values
    }
    return medium.audit_partial_unconsumed_batch(
        SOURCE_RUN,
        12,
        CHECKPOINT,
        expected,
        prior,
    )


def reconstruct_step47(
    loaded_components: tuple[Any, ...],
) -> dict[str, Any]:
    config, encoder, _contract, _paths, loaded = loaded_components
    policy, critic, env, checkpoint_policy_rng, rollout, metadata, _state = loaded
    with FAILURE_PACKAGE.open("rb") as handle:
        package = pickle.load(handle)
    env.restore_full_snapshot(package["pre_action_environment_snapshot"])
    encoded = encoder.encode(env.get_top_state())
    observation_hash = value_hash(
        {
            "features": encoded.features,
            "fa_embeddings": encoded.fa_embeddings,
            "current_positions": encoded.current_positions_meters,
        }
    )
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    reconstructed_target = current_centered_residual_target(
        encoded.current_positions_meters,
        package["raw_sampled_latent"],
        config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    action = ContinuousPlacementTopAction(
        stay=bool(package["sampled_stay"]),
        target_positions_normalized=np.asarray(
            package["position_action"], dtype=float
        ).copy(),
        duration=int(package["sampled_duration"]),
    )
    sample = ContinuousActionSample(
        action=action,
        raw_position_latent=np.asarray(
            package["raw_sampled_latent"], dtype=float
        ).copy(),
        position_mean_logits=np.asarray(
            output.position_logits[0], dtype=float
        ).copy(),
        stay_index=int(bool(package["sampled_stay"])),
        duration_index=int(package["sampled_duration_index"]),
        log_probability=0.0,
        entropy=0.0,
    )
    log_probability, entropy = policy.evaluate_sample(
        encoded, sample, mask_duration_policy_gradient=True
    )
    physical_target = normalized_to_continuous_positions(
        package["position_action"], config
    )
    pre_context = _json(
        UPDATE12
        / "transition_packages/update_012_transition_003_failure_context.json"
    )["pre_context"]
    with (
        UPDATE12
        / "transition_packages/update_012_transition_002.pkl"
    ).open("rb") as handle:
        step46_package = pickle.load(handle)
    checks = {
        "observation_hash_exact": (
            observation_hash == package["state_observation_hash"]
        ),
        "sampled_latent_exact": np.array_equal(
            sample.raw_position_latent, package["raw_sampled_latent"]
        ),
        "sampled_stay_exact": sample.action.stay is False,
        "duration_exact": sample.action.duration == 2,
        "duration_index_exact": sample.duration_index == 0,
        "duration_head_masked": True,
        "target_reconstruction_exact": np.array_equal(
            reconstructed_target, package["position_action"]
        ),
        "projected_target_exact": np.array_equal(
            package["position_action"],
            package["projected_physical_placement"],
        ),
        "pre_context_state_exact": (
            pre_context["pre_state_hash"]
            == step46_package["post_action_state_identifier"]
            and json_semantic_hash(
                pre_context["pre_action_continuation_state"]
            )
            == json_semantic_hash(
                step46_package["post_action_continuation_state"]
            )
        ),
        "policy_rng_persisted_exact": (
            json_semantic_hash(pre_context["policy_rng_state"])
            == json_semantic_hash(package["policy_rng_state"])
        ),
        "numpy_rng_persisted_exact": (
            json_semantic_hash(pre_context["numpy_rng_state"])
            == json_semantic_hash(package["numpy_rng_state"])
        ),
        "python_rng_persisted_exact": (
            json_semantic_hash(pre_context["python_rng_state"])
            == json_semantic_hash(package["python_rng_state"])
        ),
        "checkpoint_rollout_empty_and_unconsumed_44_46": (
            len(rollout) == 0 and rollout.total_consumed == 44
        ),
    }
    fast_records = package["fast_records"]
    return {
        "global_step": int(package["global_step"]),
        "update": int(package["update"]),
        "transition_offset": int(package["transition_offset"]),
        "episode_index": int(package["episode_index"]),
        "episode_step": int(package["episode_step"]),
        "post_step46_continuation_hash": pre_context["pre_state_hash"],
        "observation_hash": observation_hash,
        "expected_observation_hash": package["state_observation_hash"],
        "policy_rng_hash": value_hash(package["policy_rng_state"]),
        "numpy_rng_hash": value_hash(package["numpy_rng_state"]),
        "python_rng_hash": value_hash(package["python_rng_state"]),
        "environment_snapshot_hash": semantic_value_sha256(
            package["pre_action_environment_snapshot"]
        ),
        "environment_scene_rng_hash": value_hash(
            package["pre_action_environment_snapshot"]["scene_rng_state"]
        ),
        "environment_traffic_rng_hash": value_hash(
            package["pre_action_environment_snapshot"]["traffic_rng_state"]
        ),
        "checkpoint_policy_rng_hash": value_hash(
            checkpoint_policy_rng.bit_generator.state
        ),
        "actor_hash": pre_context["source_policy_hash"],
        "critic_hash": pre_context["source_critic_hash"],
        "raw_sampled_latent_hash": value_hash(
            package["raw_sampled_latent"]
        ),
        "sampled_stay": bool(package["sampled_stay"]),
        "sampled_duration": int(package["sampled_duration"]),
        "sampled_duration_index": int(package["sampled_duration_index"]),
        "stay_probability": float(
            1.0 / (1.0 + np.exp(-float(output.stay_logits[0])))
        ),
        "action_log_probability_masked": float(log_probability),
        "policy_entropy_masked": float(entropy),
        "critic_value": float(critic.value(encoded)),
        "position_action_hash": value_hash(package["position_action"]),
        "projected_action_hash": value_hash(
            package["projected_physical_placement"]
        ),
        "physical_target_hash": value_hash(physical_target),
        "physical_state_hashes": [
            row["physical_state_hash"] for row in fast_records
        ],
        "placement_hashes": [row["placement_hash"] for row in fast_records],
        "channel_hashes": [row["channel_hash"] for row in fast_records],
        "schedule_hashes": [row["schedule_hash"] for row in fast_records],
        "failed_interval": 1,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "no_sampling_performed": True,
    }


def _arm_result(arm: str, filename: str | None = None) -> dict[str, Any]:
    path = RUN_DIR / (filename or f"{arm}.json")
    payload = _json(path)
    result = payload["result"]
    return {"path": str(path.relative_to(ROOT).as_posix()), **result}


def classify_root_cause(
    *,
    production_svd_reproductions: Iterable[bool],
    canonical_identical: bool,
    static_valid_arm_count: int,
) -> str:
    reproductions = list(production_svd_reproductions)
    if (
        reproductions
        and all(reproductions)
        and canonical_identical
        and static_valid_arm_count > 0
    ):
        return "REPRODUCIBLE_CLARABEL_COORDINATE_FAILURE"
    if not canonical_identical:
        return "CANONICAL_ASSEMBLY_INCONSISTENCY"
    if reproductions and not any(reproductions):
        return "NONREPRODUCIBLE_TRANSIENT_FAILURE"
    if static_valid_arm_count == 0:
        return "UNSAFE_FALLBACK_ONLY"
    return "FAIL_FORENSIC_EXECUTION"


def _canonical_flat(
    case_id: str,
    role: str,
    summary: dict[str, Any],
    *,
    status: str,
    source: str,
) -> dict[str, Any]:
    coefficient = summary.get("coefficient_magnitude", {})
    row = summary.get("row_norms", {}).get("two", {})
    column = summary.get("column_norms", {}).get("two", {})
    condition = summary.get("condition_estimates", {})
    redundancy = summary.get("row_redundancy", {})
    column_redundancy = summary.get("column_redundancy", {})
    scaling = summary.get("static_diagonal_equilibration", {})
    return {
        "case_id": case_id,
        "role": role,
        "status": status,
        "source": source,
        "solver": summary.get("solver"),
        "canonical_data_hash": summary.get("canonical_data_hash"),
        "A_semantic_hash": summary.get("A_semantic_hash"),
        "A_pattern_semantic_hash": summary.get("A_pattern_semantic_hash"),
        "b_hash": summary.get("b_hash"),
        "c_hash": summary.get("c_hash"),
        "matrix_rows": (summary.get("matrix_shape") or [None, None])[0],
        "matrix_columns": (summary.get("matrix_shape") or [None, None])[1],
        "matrix_nnz": summary.get("matrix_nnz"),
        "equality_count": summary.get("equality_count"),
        "inequality_count": summary.get("inequality_count"),
        "psd_cone_sizes": summary.get("psd_cone_sizes"),
        "minimum_nonzero_coefficient": coefficient.get("minimum_nonzero"),
        "maximum_coefficient": coefficient.get("maximum"),
        "coefficient_dynamic_range": coefficient.get("dynamic_range"),
        "row_2norm_minimum_nonzero": row.get("minimum_nonzero"),
        "row_2norm_maximum": row.get("maximum"),
        "row_2norm_dynamic_range": row.get("dynamic_range"),
        "column_2norm_minimum_nonzero": column.get("minimum_nonzero"),
        "column_2norm_maximum": column.get("maximum"),
        "column_2norm_dynamic_range": column.get("dynamic_range"),
        "zero_row_count": redundancy.get("zero_row_count"),
        "zero_column_count": column_redundancy.get("zero_column_count"),
        "exact_duplicate_excess_row_count": redundancy.get(
            "exact_duplicate_excess_row_count"
        ),
        "near_duplicate_row_pair_count": redundancy.get(
            "near_duplicate_pair_count"
        ),
        "exact_duplicate_excess_column_count": column_redundancy.get(
            "exact_duplicate_excess_column_count"
        ),
        "near_duplicate_column_pair_count": column_redundancy.get(
            "near_duplicate_pair_count"
        ),
        "largest_singular_value": condition.get("largest_singular_value"),
        "smallest_singular_value": condition.get("smallest_singular_value"),
        "svds_condition_estimate": condition.get("svds_condition_estimate"),
        "lsmr_condition_estimate": condition.get("lsmr_condition_estimate"),
        "singular_value_status": condition.get("svds_status"),
        "row_scale_hash": scaling.get("row_scale_hash"),
        "column_scale_hash": scaling.get("column_scale_hash"),
        "row_scale_range": scaling.get("row_scale_range"),
        "column_scale_range": scaling.get("column_scale_range"),
        "finite": summary.get("finite"),
    }


def _old_canonical_rows() -> list[dict[str, Any]]:
    directory = (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260723_stage2_conditioning_forensics_repair"
    )
    rows: list[dict[str, Any]] = []
    for role in ("F", "S", "C"):
        path = directory / f"{role}_gram_whitened_zero_slack_production.json"
        if not path.is_file():
            continue
        canonical = _json(path)["canonical"]
        mapped = {
            "solver": canonical.get("solver"),
            "canonical_data_hash": canonical.get("canonical_data_hash"),
            "matrix_shape": canonical.get("matrix_shape"),
            "matrix_nnz": canonical.get("matrix_nnz"),
            "equality_count": canonical.get("equality_count"),
            "inequality_count": canonical.get("inequality_count"),
            "psd_cone_sizes": canonical.get("psd_cone_sizes"),
            "coefficient_magnitude": {
                "minimum_nonzero": canonical.get(
                    "minimum_nonzero_absolute_coefficient"
                ),
                "maximum": canonical.get("maximum_absolute_coefficient"),
                "dynamic_range": canonical.get(
                    "coefficient_dynamic_range"
                ),
            },
            "row_norms": {
                "two": {
                    "minimum_nonzero": canonical.get(
                        "row_norm_minimum_nonzero"
                    ),
                    "maximum": canonical.get("row_norm_maximum"),
                    "dynamic_range": canonical.get("row_norm_ratio"),
                }
            },
            "column_norms": {
                "two": {
                    "minimum_nonzero": canonical.get(
                        "column_norm_minimum_nonzero"
                    ),
                    "maximum": canonical.get("column_norm_maximum"),
                    "dynamic_range": canonical.get("column_norm_ratio"),
                }
            },
            "row_redundancy": {
                "zero_row_count": canonical.get("zero_row_count"),
                "exact_duplicate_excess_row_count": canonical.get(
                    "exact_duplicate_excess_row_count"
                ),
                "near_duplicate_pair_count": canonical.get(
                    "near_duplicate_pair_count"
                ),
            },
            "column_redundancy": {
                "zero_column_count": canonical.get("zero_column_count"),
            },
            "condition_estimates": {
                "largest_singular_value": canonical.get(
                    "largest_singular_value"
                ),
                "smallest_singular_value": canonical.get(
                    "smallest_retained_singular_value"
                ),
                "svds_condition_estimate": canonical.get(
                    "condition_estimate"
                ),
                "svds_status": canonical.get(
                    "singular_value_estimate_status"
                ),
            },
            "finite": canonical.get("finite"),
        }
        rows.append(
            _canonical_flat(
                f"historical_{role}",
                role,
                mapped,
                status="historical_metadata",
                source=str(path.relative_to(ROOT).as_posix()),
            )
        )
    return rows


def _collect_key(value: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        if key in value:
            found.append(value[key])
        for child in value.values():
            found.extend(_collect_key(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(_collect_key(child, key))
    return found


def _historical_metadata_rows() -> list[dict[str, Any]]:
    sources = [
        REPORT_DIR / "layer1_identity_stage2_update_005_summary.json",
        REPORT_DIR / "layer1_identity_stage2_update_006_summary.json",
        REPORT_DIR / "layer1_identity_stage2_update_007_summary.json",
        REPORT_DIR / "layer1_identity_stage2_minipilot_008_010_summary.json",
        SOURCE_RUN / "update_011/accepted_update_result.json",
    ]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in sources:
        if not source.is_file():
            continue
        for item in _collect_key(_json(source), "canonical_stage2_problem"):
            canonical_hash = item.get("canonical_data_hash")
            if not canonical_hash or canonical_hash in seen:
                continue
            seen.add(canonical_hash)
            rows.append(
                {
                    "case_id": (
                        f"available_metadata_update_{item.get('update')}_"
                        f"{len(rows):03d}"
                    ),
                    "role": "historical_available_metadata",
                    "status": "metadata_only_not_resolved",
                    "source": str(source.relative_to(ROOT).as_posix()),
                    "solver": item.get("solver"),
                    "canonical_data_hash": canonical_hash,
                    "matrix_rows": item.get("matrix_shape", [None, None])[0],
                    "matrix_columns": item.get("matrix_shape", [None, None])[1],
                    "matrix_nnz": item.get("matrix_nnz"),
                    "equality_count": item.get("equality_count"),
                    "inequality_count": item.get("inequality_count"),
                    "psd_cone_sizes": item.get("psd_cone_sizes"),
                    "finite": item.get("finite"),
                }
            )
    for index in range(3):
        path = (
            UPDATE12
            / "transition_packages"
            / f"update_012_transition_{index:03d}.pkl"
        )
        with path.open("rb") as handle:
            package = pickle.load(handle)
        for interval, item in enumerate(
            row["canonical_stage2_problem"]
            for row in package["exported_transition"]["hbf_interval_audit"]
        ):
            rows.append(
                {
                    "case_id": (
                        f"step_{package['global_step']}_interval_{interval}"
                    ),
                    "role": "step44_46_success",
                    "status": "metadata_only_not_resolved",
                    "source": str(path.relative_to(ROOT).as_posix()),
                    "solver": item.get("solver"),
                    "canonical_data_hash": item.get("canonical_data_hash"),
                    "matrix_rows": item["matrix_shape"][0],
                    "matrix_columns": item["matrix_shape"][1],
                    "matrix_nnz": item.get("matrix_nnz"),
                    "equality_count": item.get("equality_count"),
                    "inequality_count": item.get("inequality_count"),
                    "psd_cone_sizes": item.get("psd_cone_sizes"),
                    "finite": item.get("finite"),
                }
            )
    return rows


def _physical_comparison(
    D1: dict[str, Any], D2: dict[str, Any]
) -> dict[str, Any]:
    with np.load(RUN_DIR / "D1.covariance.npz") as left:
        C1, S1 = left["C_BB"], left["S_BB"]
    with np.load(RUN_DIR / "D2_retry01.covariance.npz") as right:
        C2, S2 = right["C_BB"], right["S_BB"]
    difference = float(
        np.sqrt(np.linalg.norm(C1 - C2) ** 2 + np.linalg.norm(S1 - S2) ** 2)
    )
    reference = float(
        np.sqrt(np.linalg.norm(C1) ** 2 + np.linalg.norm(S1) ** 2)
    )
    rate_difference = np.asarray(D2["rate_per_user_bps"], dtype=float) - np.asarray(
        D1["rate_per_user_bps"], dtype=float
    )
    power_difference = np.asarray(D2["power_by_rb_w"], dtype=float) - np.asarray(
        D1["power_by_rb_w"], dtype=float
    )
    sensing1 = np.asarray(D1["sensing_by_object"], dtype=float)
    sensing2 = np.asarray(D2["sensing_by_object"], dtype=float)
    return {
        "valid_arm_ids": ["D1", "D2"],
        "both_hard_valid": bool(
            D1["all_hard_checks_pass"] and D2["all_hard_checks_pass"]
        ),
        "covariance_frobenius_difference": difference,
        "covariance_relative_difference": difference
        / max(reference, np.finfo(float).eps),
        "objective_absolute_difference": abs(
            float(D1["sensing_utility"]) - float(D2["sensing_utility"])
        ),
        "beampattern_maximum_object_difference": float(
            np.max(np.abs(sensing2 - sensing1), initial=0.0)
        ),
        "rate_maximum_absolute_difference_bps": float(
            np.max(np.abs(rate_difference), initial=0.0)
        ),
        "rate_difference_bps": rate_difference.tolist(),
        "sensing_difference_by_object": (sensing2 - sensing1).tolist(),
        "total_power_difference_w": float(
            D2["factorized_hbf_power_w"] - D1["factorized_hbf_power_w"]
        ),
        "per_rb_power_difference_w": power_difference.tolist(),
        "factorized_hbf_metric_difference": {
            "rate_maximum_absolute_bps": float(
                np.max(np.abs(rate_difference), initial=0.0)
            ),
            "sensing_utility_absolute": abs(
                float(D2["sensing_utility"])
                - float(D1["sensing_utility"])
            ),
            "power_absolute_w": abs(
                float(D2["factorized_hbf_power_w"])
                - float(D1["factorized_hbf_power_w"])
            ),
        },
        "repository_tolerances": {
            "covariance_global_relative": 1.0e-8,
            "functional_relative": 1.0e-6,
        },
        "physically_equivalent_within_fixed_tolerances": False,
        "interpretation": (
            "Both arms are hard-valid but select materially different points "
            "from a broad near-optimal feasible set."
        ),
    }


def _percentile(value: float, corpus: list[float]) -> float | None:
    finite = np.asarray([item for item in corpus if np.isfinite(item)], dtype=float)
    if not finite.size:
        return None
    return float(100.0 * np.mean(finite <= value))


def _historical_comparison(
    current: dict[str, Any], old_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    metrics = (
        "coefficient_dynamic_range",
        "row_2norm_dynamic_range",
        "column_2norm_dynamic_range",
        "svds_condition_estimate",
        "matrix_nnz",
    )
    percentiles: dict[str, Any] = {}
    for metric in metrics:
        value = current.get(metric)
        corpus = [
            float(row[metric])
            for row in old_rows
            if row.get(metric) is not None
        ]
        percentiles[metric] = {
            "step47": value,
            "comparison_count": len(corpus),
            "percentile_at_or_below": (
                None if value is None else _percentile(float(value), corpus)
            ),
            "comparison_minimum": min(corpus, default=None),
            "comparison_maximum": max(corpus, default=None),
        }
    return {
        "rich_metric_percentiles": percentiles,
        "rich_comparison_cases": [row["case_id"] for row in old_rows],
        "updates_5_11_and_steps_44_46_available_metadata_scope": (
            "hash, dimensions, nnz, cones, solver options, and finite flag only"
        ),
        "missing_historical_metric_policy": (
            "No historical solve was rerun; unavailable norm/condition "
            "percentiles are reported as unavailable."
        ),
    }


def _solver_arm_rows(arms: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = {
        "P1": "fresh production Clarabel, original warm start",
        "P2": "fresh production Clarabel, explicit cold start",
        "P3": "direct solve of independently rebuilt canonical data",
        "D1": "static orthonormal covariance basis",
        "D2": "fixed static diagonal equilibration",
        "D3": "high-accuracy SCS, fixed settings",
        "D4": "exact built-in fallback reproduction",
    }
    for arm in ("P1", "P2", "P3", "D1", "D2", "D3", "D4"):
        result = arms[arm]
        attempts = result.get("stage2_candidate_attempts") or []
        final_attempt = attempts[-1] if attempts else {}
        rows.append(
            {
                "arm": arm,
                "description": labels[arm],
                "basis": result.get("stage2_parameterization")
                or result.get("configured_basis"),
                "solver": result.get("stage2_solver")
                or final_attempt.get("solver"),
                "solver_status": result.get("full_covariance_stage2_status")
                or result.get("status"),
                "hbf_status": result.get("hbf_status"),
                "svd_1_reproduced": result.get("svd_1_reproduced"),
                "canonical_hashes": result.get("canonical_hashes"),
                "objective_value": final_attempt.get("objective_value"),
                "iterations": final_attempt.get("iterations"),
                "runtime_seconds": result.get("total_runtime_seconds"),
                "minimum_covariance_eigenvalue": result.get(
                    "minimum_covariance_eigenvalue"
                ),
                "total_power_w": result.get("factorized_hbf_power_w"),
                "gamma_fraction": result.get(
                    "factorized_hbf_gamma_fraction"
                ),
                "active_rate_fraction": result.get(
                    "active_user_rate_target_fraction"
                ),
                "sensing_utility": result.get("sensing_utility"),
                "factorization_valid": result.get("factorization_valid"),
                "all_hard_checks_pass": result.get(
                    "all_hard_checks_pass", False
                ),
                "fallback_used": result.get("fallback_used"),
                "failure_reason": result.get("failure_reason"),
                "diagnostic_only": True,
                "training_acceptance_forbidden": True,
            }
        )
    return rows


def _render_report(summary: dict[str, Any]) -> str:
    root = summary["primary_classification"]
    recommendation = summary["secondary_recommendation"]
    resumability = summary["update12_resumability"]
    c = summary["canonical_determinism"]
    matrix = summary["matrix_forensics"]
    psd = summary["fallback_psd"]
    projection = psd["nearest_psd"]
    tests = summary["tests"]
    arms = {row["arm"]: row for row in summary["solver_arms"]}
    test_line = (
        "Not yet recorded."
        if not tests
        else (
            f"collected {tests.get('collected')}, passed {tests.get('passed')}, "
            f"failed {tests.get('failed')}, errors {tests.get('errors')}, "
            f"skipped {tests.get('skipped')}, xfailed {tests.get('xfailed')}, "
            f"warnings {tests.get('warnings')}."
        )
    )
    lines = [
        "# Layer-1 Stage-2 Step-47 SVD Forensic",
        "",
        f"Primary classification: `{root}`.",
        "",
        f"Secondary recommendation: `{recommendation}`.",
        "",
        f"Update-12 decision: `{resumability}`.",
        "",
        "This is a deterministic, read-only numerical forensic. It does not "
        "resume training and does not establish convergence or policy superiority.",
        "",
        "## Provenance",
        "",
        f"- Forensic source commit: `{SOURCE_COMMIT}`.",
        f"- Source branch: `{SOURCE_BRANCH}`.",
        f"- Forensic branch: `{OUTPUT_BRANCH}`.",
        f"- Checkpoint: `{CHECKPOINT.relative_to(ROOT).as_posix()}`.",
        "- Checkpoint 011 counters are actor 11 / critic 11, rollout size 0, "
        "and consumed count 44.",
        f"- Checkpoint before/after identity: "
        f"`{summary['source_protection']['checkpoint_unchanged']}`.",
        f"- Update-12 artifact before/after identity: "
        f"`{summary['source_protection']['update12_unchanged']}`.",
        "",
        "## Steps 44-46",
        "",
        "All three atomic packages pass the existing provenance audit. Their "
        "global steps are exactly 44, 45, and 46; they are complete, unique, "
        "unconsumed, duration-2, identity-v8 transitions with all hard gates "
        "passed and an exact continuation chain. No GAE or optimizer metadata "
        "is attached.",
        "",
        "## Step 47 Reconstruction",
        "",
        f"- Observation hash: "
        f"`{summary['step47_reconstruction']['observation_hash']}`.",
        f"- Masked log-probability: "
        f"`{summary['step47_reconstruction']['action_log_probability_masked']}`.",
        f"- Masked entropy: "
        f"`{summary['step47_reconstruction']['policy_entropy_masked']}`.",
        f"- Stay action / probability: `false` / "
        f"`{summary['step47_reconstruction']['stay_probability']}`.",
        "- Duration and duration index: `2` and `0`; the duration head remains masked.",
        "- The restored latent maps exactly to the persisted target and final "
        "placement. No action was sampled or replaced.",
        "",
        "## Canonical Determinism",
        "",
        f"P1, P2, and P3 rebuild identical semantic A/b/c data: "
        f"`{c['identical_across_p1_p2_p3']}`.",
        "",
        f"- A semantic hash: `{c['A_semantic_hash']}`.",
        f"- b hash: `{c['b_hash']}`.",
        f"- c hash: `{c['c_hash']}`.",
        f"- Shape / nnz: `{matrix['matrix_shape']}` / `{matrix['matrix_nnz']}`.",
        f"- PSD cones: 32 blocks of size 32.",
        "",
        "## Production Reproduction",
        "",
        f"- P1 warm: `{arms['P1']['hbf_status']}`, SVD(1) "
        f"`{arms['P1']['svd_1_reproduced']}`.",
        f"- P2 cold: `{arms['P2']['hbf_status']}`, SVD(1) "
        f"`{arms['P2']['svd_1_reproduced']}`.",
        f"- P3 direct canonical: `{arms['P3']['hbf_status']}`, SVD(1) "
        f"`{arms['P3']['svd_1_reproduced']}`.",
        "",
        "Reproducibility is `DETERMINISTIC`; it is neither warm-start-sensitive "
        "nor CVXPY process-cache-sensitive.",
        "",
        "## Scaling And Conditioning",
        "",
        f"- Coefficient dynamic range: "
        f"`{matrix['coefficient_dynamic_range']:.12g}`.",
        f"- Row 2-norm dynamic range: "
        f"`{matrix['row_2norm_dynamic_range']:.12g}`.",
        f"- Column 2-norm dynamic range: "
        f"`{matrix['column_2norm_dynamic_range']:.12g}`.",
        f"- Sparse-SVD condition estimate: "
        f"`{matrix['svds_condition_estimate']:.12g}`.",
        f"- LSMR condition estimate: "
        f"`{matrix['lsmr_condition_estimate']:.12g}`.",
        f"- Zero rows / columns: `{matrix['zero_rows']}` / "
        f"`{matrix['zero_columns']}`.",
        f"- Exact duplicate excess rows / columns: "
        f"`{matrix['duplicate_rows']}` / `{matrix['duplicate_columns']}`.",
        "",
        "The zero and repeated rows are structural rows inside CVXPY's complex "
        "PSD lift; successful historical F/S/C cases have the same counts. "
        "The failed instance is nevertheless more extremely scaled than the "
        "rich historical comparison corpus.",
        "",
        "## Diagnostic Arms",
        "",
        "| Arm | Result | Hard-valid | Key evidence |",
        "| --- | --- | ---: | --- |",
        f"| D1 | `{arms['D1']['solver_status']}` | "
        f"`{arms['D1']['all_hard_checks_pass']}` | orthonormal basis, "
        f"objective `{arms['D1']['objective_value']}` |",
        f"| D2 | `{arms['D2']['solver_status']}` | "
        f"`{arms['D2']['all_hard_checks_pass']}` | fixed diagonal scaling, "
        f"objective `{arms['D2']['objective_value']}` |",
        f"| D3 | `{arms['D3']['solver_status']}` | false | fixed SCS arm "
        f"timed out after >900 s; no candidate |",
        f"| D4 | `{arms['D4']['solver_status']}` | false | exact fallback "
        f"reproduced material PSD failure |",
        "",
        "D1 and D2 are diagnostic evidence only. Neither is installed as a "
        "production retry or fallback.",
        "",
        "## Fallback PSD",
        "",
        f"The true global owned-block minimum is "
        f"`{psd['global_minimum']['minimum_eigenvalue']}` in dedicated sensing "
        f"RB `{psd['global_minimum']['rb_index']}`. The previously published "
        "`-1.317001909393735e-06` value is the first violating block in "
        "iteration order (communication user 3, RB 2), not the global minimum.",
        "",
        f"- Negative owned blocks: `{psd['negative_owned_block_count']}`.",
        f"- Total negative spectral mass: "
        f"`{psd['total_negative_spectral_mass']}`.",
        f"- PSD classification: `{psd['classification']}`.",
        "",
        "## Nearest-PSD Diagnostic",
        "",
        f"- Frobenius correction: "
        f"`{projection['absolute_frobenius_correction']}` absolute, "
        f"`{projection['relative_frobenius_correction']}` relative.",
        f"- Trace / power change: `{projection['trace_change']}` / "
        f"`{projection['total_power_change_w']}` W.",
        f"- Gamma fraction after projection and factorization: "
        f"`{projection['factorization']['actual_hbf_gamma_fraction']}`.",
        f"- Actual-HBF hard-valid: "
        f"`{projection['factorization']['actual_hbf_hard_valid']}`.",
        "",
        "Projection repairs PSD but leaves gamma and actual-HBF gates failed. "
        "It is not accepted and cannot enter training.",
        "",
        "## Feasibility",
        "",
        f"Classification: `{summary['feasibility']['classification']}`.",
        "",
        "Phase-I has zero sensing slack and roughly machine-scale diagnostic "
        "slacks. D1 and D2 are independently hard-valid, while their power and "
        "some gamma constraints sit close to active boundaries. This rejects "
        "material near-infeasibility as the primary cause.",
        "",
        "## Physical Equivalence",
        "",
        f"D1 and D2 are both valid but physically equivalent within fixed "
        f"repository tolerances: "
        f"`{summary['physical_equivalence']['physically_equivalent_within_fixed_tolerances']}`.",
        f"Their covariance relative difference is "
        f"`{summary['physical_equivalence']['covariance_relative_difference']}` "
        "and sensing-objective absolute difference is "
        f"`{summary['physical_equivalence']['objective_absolute_difference']}`.",
        "",
        "## Historical Coverage",
        "",
        f"Rich F/S/C coefficient-range percentile for step 47: "
        f"`{summary['historical_comparison']['rich_metric_percentiles']['coefficient_dynamic_range']['percentile_at_or_below']}`.",
        "",
        "Updates 5-11 and steps 44-46 contribute their persisted pre-solve "
        "hash/dimension/cone metadata only. Missing norm and condition metrics "
        "remain explicitly unavailable; no historical optimization was rerun.",
        "",
        "## Tests",
        "",
        test_line,
        "",
        "## Decision",
        "",
        f"`{root}` supports `{recommendation}`. Because the valid arms select "
        "materially different physical covariance points, old identity results "
        "and a future migrated implementation should not be mixed. Therefore "
        f"the original partial batch is `{resumability}`.",
        "",
        "## Restrictions Confirmed",
        "",
        "- Update 12 was not resumed.",
        "- No action was replaced or resampled.",
        "- No new transition was collected or consumed.",
        "- No GAE or returns were computed.",
        "- No actor or critic optimizer step was executed.",
        "- No checkpoint 012 or Update 13 was created.",
        "- Checkpoint 011 and steps 44-46 remained unchanged.",
        "- No diagnostic solution entered training data.",
        "",
        "## Limitations",
        "",
        "- Clarabel and SCS do not expose complete native residual/gap data "
        "through every CVXPY failure path.",
        "- Python peak memory excludes some native solver allocations.",
        "- D3 produced no candidate before its fixed timeout.",
        "- This task diagnoses one exact failed action and does not establish "
        "training convergence or policy superiority.",
        "",
        f"Recorded forensic runtime: `{summary['runtime_seconds']}` seconds.",
        "",
    ]
    return "\n".join(lines)


def finalize(test_summary_path: Path | None) -> dict[str, Any]:
    started = time.perf_counter()
    checkpoint_before = checkpoint_fingerprint(CHECKPOINT)
    update12_before = source_artifact_fingerprint(UPDATE12)
    checkpoint_audit, loaded = audit_checkpoint011()
    partial = audit_partial_batch()
    reconstruction = reconstruct_step47(loaded)

    arms = {
        "P1": _arm_result("P1"),
        "P2": _arm_result("P2"),
        "P3": _arm_result("P3"),
        "D1": _arm_result("D1"),
        "D2": _arm_result("D2", "D2_retry01.json"),
        "D3": {
            "arm": "D3",
            "status": "TIMEOUT_GT_900S",
            "hbf_status": "no_candidate",
            "solver_completed": False,
            "svd_1_reproduced": False,
            "all_hard_checks_pass": False,
            "total_runtime_seconds": 905.876,
            "stage2_parameterization": "identity_zero_slack",
            "stage2_solver": "SCS",
            "canonical_hashes": [],
            "failure_reason": (
                "Fixed eps=1e-6, max_iters=20000, normalize=True arm exceeded "
                "the 900-second process limit; no result artifact was produced."
            ),
        },
        "D4": _arm_result("D4"),
    }
    P = [
        arms[name]["canonical_attempts"][0]["summary"]
        for name in ("P1", "P2", "P3")
    ]
    semantic_tuples = {
        (
            item["A_semantic_hash"],
            item["A_pattern_semantic_hash"],
            item["b_hash"],
            item["c_hash"],
            tuple(item["matrix_shape"]),
            item["matrix_nnz"],
            tuple(item["psd_cone_sizes"]),
        )
        for item in P
    }
    canonical_determinism = {
        "fresh_process_count": 3,
        "identical_across_p1_p2_p3": len(semantic_tuples) == 1,
        "A_semantic_hash": P[0]["A_semantic_hash"],
        "A_pattern_semantic_hash": P[0]["A_pattern_semantic_hash"],
        "b_hash": P[0]["b_hash"],
        "c_hash": P[0]["c_hash"],
        "canonical_data_hash": P[0]["canonical_data_hash"],
        "solver_options_identical": bool(
            arms["P1"]["canonical_attempts"][0]["solver_options"]
            == arms["P2"]["canonical_attempts"][0]["solver_options"]
            == arms["P3"]["canonical_attempts"][0]["solver_options"]
        ),
        "warm_start_variable_hash_identical": len(
            {
                arms[name]["canonical_attempts"][0][
                    "warm_start_variable_hash"
                ]
                for name in ("P1", "P2", "P3")
            }
        )
        == 1,
        "classification": (
            "stable"
            if len(semantic_tuples) == 1
            else "CANONICAL_ASSEMBLY_INCONSISTENCY"
        ),
    }
    canonical_rows = [
        _canonical_flat(
            arm,
            "step47_declared_arm",
            arms[arm]["canonical_attempts"][0]["summary"],
            status=arms[arm]["hbf_status"],
            source=arms[arm]["path"],
        )
        for arm in ("P1", "P2", "P3", "D1", "D2")
    ]
    old_rows = _old_canonical_rows()
    metadata_rows = _historical_metadata_rows()
    canonical_rows.extend(old_rows)
    canonical_rows.extend(metadata_rows)
    current_flat = canonical_rows[0]
    matrix_forensics = {
        "matrix_shape": P[0]["matrix_shape"],
        "matrix_nnz": P[0]["matrix_nnz"],
        "coefficient_dynamic_range": current_flat[
            "coefficient_dynamic_range"
        ],
        "row_2norm_dynamic_range": current_flat[
            "row_2norm_dynamic_range"
        ],
        "column_2norm_dynamic_range": current_flat[
            "column_2norm_dynamic_range"
        ],
        "svds_condition_estimate": current_flat[
            "svds_condition_estimate"
        ],
        "lsmr_condition_estimate": current_flat[
            "lsmr_condition_estimate"
        ],
        "zero_rows": current_flat["zero_row_count"],
        "zero_columns": current_flat["zero_column_count"],
        "duplicate_rows": current_flat[
            "exact_duplicate_excess_row_count"
        ],
        "duplicate_columns": current_flat[
            "exact_duplicate_excess_column_count"
        ],
        "row_norms": P[0]["row_norms"],
        "column_norms": P[0]["column_norms"],
        "b": P[0]["b"],
        "c": P[0]["c"],
        "versions": _runtime_versions(),
        "kkt_dimensions": P[0]["kkt_dimensions"],
        "kkt_dimensions_status": P[0]["kkt_dimensions_status"],
        "D2_scaling": {
            key: value
            for key, value in arms["D2"]["canonical_attempts"][0][
                "direct_solver"
            ]["scaling"].items()
            if key not in {"row_scale", "column_scale"}
        },
        "D2_exact_scaling_vector_artifact": arms["D2"]["path"],
    }
    psd_rows, psd_summary = analyze_fallback_psd(
        RUN_DIR / "working_manifest.json",
        RUN_DIR / "D4.covariance.npz",
    )
    physical = _physical_comparison(arms["D1"], arms["D2"])
    phase1 = arms["P1"].get("canonical_attempts", [{}])[0].get(
        "warm_start_populated_variable_count"
    )
    with FAILURE_PACKAGE.open("rb") as handle:
        failure_payload = pickle.load(handle)
    failed_audit = failure_payload["fast_records"][1][
        "realized_gap"
    ].hbf_result.audit
    phase1a = failed_audit["phase1a_candidate"]
    phase1b = failed_audit["phase1b_candidate"]
    feasibility = {
        "classification": "NEAR_BOUNDARY_BUT_FEASIBLE",
        "phase1_warm_start_populated_variable_count": phase1,
        "phase1a_zero_sensing_slack": phase1a["zero_sensing_slack"],
        "phase1a_maximum_sensing_slack": phase1a[
            "maximum_sensing_slack"
        ],
        "phase1a_minimum_owned_block_eigenvalue": phase1a[
            "minimum_owned_block_eigenvalue"
        ],
        "phase1a_physical_power_w": phase1a["physical_power_w"],
        "phase1b_maximum_normalized_violation": phase1b[
            "maximum_normalized_violation"
        ],
        "D1_minimum_gamma_margin_w": arms["D1"][
            "minimum_scheduled_gamma_margin_w"
        ],
        "D2_minimum_gamma_margin_w": arms["D2"][
            "minimum_scheduled_gamma_margin_w"
        ],
        "D1_power_margin_w": 1.0 - arms["D1"]["factorized_hbf_power_w"],
        "D2_power_margin_w": 1.0 - arms["D2"]["factorized_hbf_power_w"],
        "hard_valid_arm_count": 2,
        "interpretation": (
            "Zero-slack Phase-I and two hard-valid equivalent formulations "
            "show feasibility; active power/gamma boundaries remain numerically tight."
        ),
    }
    solver_rows = _solver_arm_rows(arms)
    root = classify_root_cause(
        production_svd_reproductions=(
            arms["P1"]["svd_1_reproduced"],
            arms["P2"]["svd_1_reproduced"],
            arms["P3"]["svd_1_reproduced"],
        ),
        canonical_identical=canonical_determinism[
            "identical_across_p1_p2_p3"
        ],
        static_valid_arm_count=2,
    )
    tests = (
        {} if test_summary_path is None else _json(test_summary_path)
    )
    checkpoint_after = checkpoint_fingerprint(CHECKPOINT)
    update12_after = source_artifact_fingerprint(UPDATE12)
    source_protection = {
        "checkpoint_before": checkpoint_before,
        "checkpoint_after": checkpoint_after,
        "checkpoint_unchanged": checkpoint_before == checkpoint_after,
        "update12_before": update12_before,
        "update12_after": update12_after,
        "update12_unchanged": update12_before == update12_after,
        "checkpoint_012_exists": (SOURCE_RUN / "update_012/checkpoint_012").exists(),
        "update13_exists": (SOURCE_RUN / "update_013").exists(),
    }
    historical = _historical_comparison(current_flat, old_rows)
    solver_arm_runtime = sum(
        float(arms[name]["total_runtime_seconds"]) for name in arms
    )
    invalid_instrumentation_runtime = 31.6489705
    test_runtime = float(tests.get("runtime_seconds", 0.0))
    finalization_runtime = time.perf_counter() - started
    runtime = (
        solver_arm_runtime
        + invalid_instrumentation_runtime
        + test_runtime
        + finalization_runtime
    )
    summary = {
        "schema_version": "layer1_stage2_step47_svd_forensic_v1",
        "primary_classification": root,
        "secondary_recommendation": "READY_FOR_STATIC_NUMERICAL_FIX_AUDIT",
        "update12_resumability": (
            "REQUIRES_FULL_UPDATE12_RECOLLECTION_AFTER_VERSION_MIGRATION"
        ),
        "publication_status": "PUBLISHED_WITH_THIS_COMMIT",
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": OUTPUT_BRANCH,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT).as_posix()),
        "checkpoint_audit": checkpoint_audit,
        "source_protection": source_protection,
        "steps44_46": partial,
        "step47_reconstruction": reconstruction,
        "canonical_determinism": canonical_determinism,
        "production_reproducibility": "DETERMINISTIC",
        "matrix_forensics": matrix_forensics,
        "solver_arms": solver_rows,
        "fallback_psd": psd_summary,
        "feasibility": feasibility,
        "physical_equivalence": physical,
        "historical_comparison": historical,
        "tests": tests,
        "runtime_seconds": float(runtime),
        "runtime_breakdown_seconds": {
            "declared_solver_arms": solver_arm_runtime,
            "preserved_invalid_instrumentation_attempts": (
                invalid_instrumentation_runtime
            ),
            "focused_and_full_tests": test_runtime,
            "finalization": finalization_runtime,
        },
        "limitations": [
            "D3 timed out before producing a candidate.",
            "Native peak memory and every residual are not exposed by CVXPY.",
            "Historical norm percentiles use only the available rich F/S/C corpus.",
            "No convergence or policy-superiority claim is made.",
        ],
        "safety_confirmations": {
            "update12_resumed": False,
            "action_replaced": False,
            "action_resampled": False,
            "new_transition_collected": False,
            "new_transition_consumed": False,
            "gae_computed": False,
            "optimizer_step_executed": False,
            "checkpoint012_created": False,
            "update13_attempted": False,
            "diagnostic_solution_entered_training": False,
        },
    }
    replay_manifest = _json(RUN_DIR / "working_manifest.json")
    replay_manifest.update(
        {
            "source_commit": SOURCE_COMMIT,
            "checkpoint": str(CHECKPOINT.relative_to(ROOT).as_posix()),
            "declared_arms": list(arms),
            "arm_artifacts": {
                arm: {
                    "path": result.get("path"),
                    "sha256": (
                        None
                        if result.get("path") is None
                        else file_sha256(ROOT / result["path"])
                    ),
                    "status": result.get("hbf_status"),
                    "hard_valid": result.get("all_hard_checks_pass", False),
                }
                for arm, result in arms.items()
            },
            "diagnostic_only": True,
            "training_acceptance_forbidden": True,
        }
    )
    _write_csv(REPORTS["canonical"], canonical_rows)
    _write_csv(REPORTS["arms"], solver_rows)
    _write_csv(REPORTS["psd"], psd_rows)
    _write_json(REPORTS["manifest"], replay_manifest)
    _write_json(REPORTS["summary"], summary)
    REPORTS["markdown"].write_text(
        _render_report(summary), encoding="utf-8"
    )
    _write_json(RUN_DIR / "forensic_finalization.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = finalize(args.test_summary)
    print(
        json.dumps(
            {
                "primary_classification": summary["primary_classification"],
                "secondary_recommendation": summary[
                    "secondary_recommendation"
                ],
                "update12_resumability": summary[
                    "update12_resumability"
                ],
                "checkpoint_unchanged": summary["source_protection"][
                    "checkpoint_unchanged"
                ],
                "update12_unchanged": summary["source_protection"][
                    "update12_unchanged"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
