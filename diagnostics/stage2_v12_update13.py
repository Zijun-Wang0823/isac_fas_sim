from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from diagnostics import stage2_v11_update12 as base
from diagnostics.stage2_v12_migration import _load_target
from diagnostics.stage2_v12_update12 import (
    _configure_v12,
    _v12_transition_gate,
)
from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import semantic_value_sha256


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "9f90bc6fb746a6fdb66810a4e5078d453d202631"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260802_v12_d1_svd_fallback/update_012/checkpoint_012"
)
RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260803_v12_core_effect_continuation"
)
AUTHORIZATION_PATH = (
    ROOT
    / "docs/releases"
    / "layer1_stage2_v12_checkpoint012_continuation_authorization.json"
)


def _load_authorization(path: Path) -> tuple[dict[str, Any], str]:
    payload = json.loads(path.resolve().read_text(encoding="utf-8"))
    checks = dict(payload.get("checks") or {})
    required = {
        "checkpoint_012_technically_valid",
        "checkpoint_012_core_communication_valid",
        "checkpoint_012_core_sensing_valid",
        "checkpoint_012_aggregate_heldout_behavior_valid",
        "worst_state_composite_reward_warning_acknowledged",
        "update_13_authorized",
        "checkpoint_012_reload_passed",
        "no_pending_partial_batch",
    }
    if payload.get("schema_version") != "checkpoint012_continuation_authorization_v1":
        raise RuntimeError("checkpoint-012 continuation authorization schema mismatch")
    if not required.issubset(checks) or not all(checks[key] is True for key in required):
        raise RuntimeError("checkpoint-012 continuation authorization did not pass")
    if payload.get("stage2_numerical_contract_hash") != V12_STAGE2_NUMERICAL_CONTRACT_HASH:
        raise RuntimeError("authorization numerical-contract hash mismatch")
    if Path(payload.get("checkpoint", "")).resolve() != SOURCE_CHECKPOINT.resolve():
        raise RuntimeError("authorization checkpoint path mismatch")
    stored_hash = str(payload.get("authorization_hash", ""))
    unhashed = dict(payload)
    unhashed.pop("authorization_hash", None)
    computed_hash = semantic_value_sha256(unhashed)
    if stored_hash != computed_hash:
        raise RuntimeError("authorization semantic hash mismatch")
    return payload, computed_hash


def _configure_base(authorization_path: Path = AUTHORIZATION_PATH) -> None:
    authorization, authorization_hash = _load_authorization(authorization_path)
    runtime = _load_target(SOURCE_CHECKPOINT)[6]._hbf_runtime_metadata()
    base.UPDATE = 13
    base.GLOBAL_STEPS = (48, 49, 50, 51)
    base.DEFAULT_RUN_DIR = RUN_DIR
    base.MIGRATION_DIR = SOURCE_CHECKPOINT
    base.TARGET_HBF_HASH = runtime["effective_hbf_algorithm_hash"]
    base.TARGET_HBF_SCHEMA = runtime["hbf_algorithm_hash_schema"]
    base.V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA = (
        V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
    )
    base.V11_STAGE2_NUMERICAL_CONTRACT_HASH = V12_STAGE2_NUMERICAL_CONTRACT_HASH
    base._load_target = _load_target
    base._configure_v11 = _configure_v12
    base._v11_transition_gate = _v12_transition_gate
    base.TRANSITION_CONTEXT_SCHEMA = "stage2_v12_update13_transition_context_v1"
    base.RESULT_SCHEMA = "stage2_v12_update13_result_v1"
    base.CHECKPOINT_PROVENANCE_SCHEMA = "stage2_v12_update13_checkpoint_provenance_v1"
    base.CHECKPOINT_EXPECTED_SCHEMA = "stage2_v12_checkpoint013_expected_identity_v1"
    base.CHECKPOINT_RELOAD_SCHEMA = "stage2_v12_checkpoint013_reload_v1"
    base.ROLLOUT_SOURCE = "fresh_v12_update13_rollout"
    base.AUTHORITY_CHECK_NAME = "v12_d2_primary_d1_svd_fallback_authority"
    base.AUTHORITY_GATE_KEY = "v12_fallback_actual_hbf_authority_gate"
    base.SOURCE_CHECKPOINT_CHECK_NAME = "source_checkpoint_012_v12"
    base.ALL_AUTHORITY_GATES_CHECK_NAME = "all_v12_authority_gates_pass"
    base.INITIAL_FAILURE_CLASSIFICATION = "FAIL_UPDATE13_NUMERICAL_OR_FINAL_EFFECT"
    base.ON_POLICY_FAILURE_CLASSIFICATION = "FAIL_UPDATE13_ON_POLICY_INTEGRITY"
    base.PERSISTENCE_FAILURE_CLASSIFICATION = "FAIL_UPDATE13_PERSISTENCE"
    base.PROVENANCE_FAILURE_CLASSIFICATION = "FAIL_CORE_EFFECT_PROVENANCE"
    base.PASS_CLASSIFICATION = "PASS_UPDATE13_V12"
    base.CHECKPOINT_RELOAD_FAILURE_CLASSIFICATION = "FAIL_CHECKPOINT013_RELOAD"
    base.RELOAD_MODULE = "diagnostics.stage2_v12_update13"
    base.ROOT_SOURCE_COMMIT = SOURCE_COMMIT
    base.ADDITIONAL_CHECKPOINT_PROVENANCE = {
        "core_effect_evaluation_schema": authorization[
            "core_effect_evaluation_schema"
        ],
        "core_effect_evaluation_hash": authorization[
            "core_effect_evaluation_hash"
        ],
        "checkpoint012_continuation_authorization_hash": authorization_hash,
        "update_13_authorized_by_core_effect_v2": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "reload"), default="run")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--authorization", type=Path, default=AUTHORIZATION_PATH)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_base(args.authorization.resolve())
    if args.mode == "reload":
        if args.checkpoint is None or args.output is None:
            raise ValueError("reload mode requires checkpoint and output")
        result = base._reload_checkpoint(
            args.checkpoint.resolve(), args.output.resolve()
        )
        print(json.dumps({"reload_passed": result["all_checks_pass"]}))
    else:
        result = base.run_update(args.run_dir.resolve())
        print(
            json.dumps(
                {
                    "classification": result["classification"],
                    "all_checks_pass": result["all_checks_pass"],
                }
            )
        )
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
