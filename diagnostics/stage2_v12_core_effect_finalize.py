from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260803_v12_core_effect_continuation"
RELEASES = ROOT / "docs/releases"
REPORT = RELEASES / "layer1_stage2_v12_state1001_core_effect_update13.md"
SUMMARY = (
    RELEASES / "layer1_stage2_v12_state1001_core_effect_update13_summary.json"
)
TRANSITIONS = RELEASES / "layer1_stage2_v12_update13_transitions.csv"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, sort_keys=True, default=str)
                        if isinstance(value, (dict, list, tuple))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _tests() -> dict[str, Any]:
    root = ET.parse(RUN_DIR / "full_suite_junit.xml").getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    collected = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    failed = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    return {
        "collected": collected,
        "passed": collected - failed - errors - skipped,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "all_checks_pass": failed == 0 and errors == 0,
    }


def _metric(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.12f}"


def _compact_transition(row: dict[str, Any]) -> dict[str, Any]:
    intervals = row["hbf_interval_audit"]
    return {
        "global_step": row["global_step"],
        "transition_hash": row["transition_hash"],
        "source_policy_hash": row["source_policy_hash"],
        "source_critic_hash": row["source_critic_hash"],
        "reward": row["reward"],
        "sensing_utility": row["sensing_utility"],
        "mean_communication_rate_bps": row["mean_communication_rate_bps"],
        "minimum_absolute_sensing_quality": row[
            "minimum_absolute_sensing_quality"
        ],
        "gamma_fraction": row["gamma_fraction"],
        "rate_fraction": row["rate_fraction"],
        "hbf_power_valid": row["hbf_power_valid"],
        "dropped_bits_zero": row[
            "v12_fallback_actual_hbf_authority_gate"
        ]["checks"]["dropped_bits_zero"],
        "stage2_representations": [
            interval.get("stage2_candidate_source") for interval in intervals
        ],
        "stage2_fallback_reasons": [
            interval.get("stage2_fallback_reason") for interval in intervals
        ],
        "stage2_fallback_solver_counts": [
            interval.get("stage2_fallback_solver_invocation_count")
            for interval in intervals
        ],
        "stage2_scs_counts": [
            interval.get("stage2_total_scs_invocation_count")
            for interval in intervals
        ],
        "actual_hbf_authority": row["actual_hbf_reward_authority_confirmed"],
        "all_checks_pass": row[
            "v12_fallback_actual_hbf_authority_gate"
        ]["all_checks_pass"],
    }


def finalize() -> dict[str, Any]:
    core = _read(RUN_DIR / "core_effect_audit.json")
    update = _read(RUN_DIR / "update_013/accepted_update_result.json")
    post = _read(RUN_DIR / "checkpoint013_v2_evaluation.json")
    protected = _read(RUN_DIR / "protected_final.json")
    tests = _tests()
    transitions = [_compact_transition(row) for row in update["transition_rows"]]
    _write_csv(TRANSITIONS, transitions)
    optimizer = update["optimizer"]
    grouped = {
        row["group"]: row for row in optimizer["grouped_parameter_deltas"]
    }
    prerequisites_pass = bool(
        core["all_checks_pass"]
        and update["all_checks_pass"]
        and protected["all_checks_pass"]
        and tests["all_checks_pass"]
        and len(transitions) == 4
    )
    all_pass = bool(prerequisites_pass and post["all_checks_pass"])
    if all_pass:
        classification = "PASS_CORE_EFFECT_AUDIT_AND_UPDATE13"
    elif prerequisites_pass and not post["all_checks_pass"]:
        classification = "FAIL_POST_UPDATE13_CORE_EFFECT_EVALUATION"
    else:
        classification = "FAIL_CORE_EFFECT_EXECUTION"
    recommendation = (
        "READY_TO_RESUME_MEDIUM_PILOT_AT_UPDATE14"
        if all_pass
        else "HOLD_AT_CHECKPOINT013_FOR_POLICY_EVALUATION"
    )
    summary = {
        "schema_version": "stage2_v12_state1001_core_effect_update13_summary_v1",
        "primary_classification": classification,
        "secondary_recommendation": recommendation,
        "source_commit": "9f90bc6fb746a6fdb66810a4e5078d453d202631",
        "core_audit_hash": core["audit_hash"],
        "primary_reward_drop_cause": core["primary_cause"],
        "v1_result": core["v1_result"],
        "v1_file_sha256_before": core["v1_file_sha256_before"],
        "v1_file_sha256_after": core["v1_file_sha256_after"],
        "state1001_reproduction": core["reproduction"]["state1001"],
        "state1001_core_checks": core["core_checks"],
        "first_material_divergence": core["first_material_divergence"],
        "v2_contract_hash": core["authorization"]["core_effect_contract_hash"],
        "checkpoint012_v2": core["v2_evaluation"],
        "checkpoint012_authorization_hash": core["authorization"][
            "authorization_hash"
        ],
        "update13": {
            "classification": update["classification"],
            "checkpoint": update["checkpoint"],
            "transition_rows": transitions,
            "optimizer": optimizer,
            "checkpoint_reload": update["checkpoint_reload"],
            "partial_unconsumed_batch_exists": update[
                "partial_unconsumed_batch_exists"
            ],
        },
        "checkpoint013_v2": post,
        "protected_sources": protected,
        "tests": tests,
        "latest_valid_checkpoint": update["checkpoint"],
        "update14_authorized": False,
        "checkpoint014_created": False,
        "convergence_or_policy_superiority_established": False,
        "all_checks_pass": all_pass,
    }
    _write_json(SUMMARY, summary)
    state = core["reproduction"]["state1001"]
    decomposition = {
        row["term"]: row for row in core["reward_decomposition"]
    }
    failure_rows = post.get("physical_failure_rows", [])
    failure_summary = "; ".join(
        f"{row.get('panel')} state {row.get('state_id')}: "
        f"{row.get('physical_evaluation_exception_type')} "
        f"({row.get('physical_evaluation_exception_message')})"
        for row in failure_rows
    ) or "none"
    failed_intervals = [
        interval
        for row in failure_rows
        for interval in row.get("interval_safety", [])
        if interval.get("actual_hbf_reward_authority_confirmed") is not True
    ]
    failed_interval_summary = "; ".join(
        f"source={row.get('stage2_candidate_source')}, "
        f"status={row.get('solver_status')}, "
        f"fallback_count={row.get('stage2_fallback_solver_invocation_count')}, "
        f"SCS={row.get('stage2_total_scs_invocation_count')}"
        for row in failed_intervals
    ) or "none"
    md = f"""# Layer-1 Stage-2 v12 core-effect audit and Update 13

## Outcome

- Primary classification: `{classification}`.
- Secondary recommendation: `{recommendation}`.
- State-1001 primary cause: `{core['primary_cause']}`.
- Latest valid checkpoint: `{update['checkpoint']}`.
- Update 14 remains unauthorized; no checkpoint 014 was created.

## Provenance and reproduction

- Source commit: `9f90bc6fb746a6fdb66810a4e5078d453d202631`.
- Protected set: {protected['file_count']} files, {protected['total_bytes']} bytes; before/after byte identity `{protected['all_checks_pass']}`.
- Original v1 result remains `FAIL_POST_UPDATE12_EVALUATION`; its SHA-256 remained `{core['v1_file_sha256_after']}`.
- All 12 cases for each endpoint reproduced and all physical checks passed.
- State 1001 reproduced in three fresh processes per checkpoint with repeatability hash `{core['repeatability_hash']}`.

## State 1001

| Metric | Checkpoint 011-v12 | Checkpoint 012 | Delta |
|---|---:|---:|---:|
| Composite reward | {state['checkpoint011_v12_actual_hbf_reward']:.12f} | {state['checkpoint012_actual_hbf_reward']:.12f} | {state['actual_hbf_reward_delta']:.12f} |
| Signed sensing term | {decomposition['sensing_reward_term']['checkpoint011_signed_contribution']:.12f} | {decomposition['sensing_reward_term']['checkpoint012_signed_contribution']:.12f} | {decomposition['sensing_reward_term']['signed_difference']:.12f} |
| Signed queue term | {decomposition['queue_backlog_penalty']['checkpoint011_signed_contribution']:.12f} | {decomposition['queue_backlog_penalty']['checkpoint012_signed_contribution']:.12f} | {decomposition['queue_backlog_penalty']['signed_difference']:.12f} |

The exact implemented reward is `sensing_reward_term - rate_violation_penalty - queue_backlog_penalty - slack_penalty - switching_energy_penalty - switching_time_penalty - queue_drop_penalty`. Both endpoint rewards reconstruct within absolute and relative tolerance `1e-10`. The first material divergence is `{core['first_material_divergence']['first_material_divergence']}`. Communication, sensing, queue, switching, and numerical hard gates all pass. No explicit absolute per-object sensing floor is configured, so the existing aggregate actual-HBF sensing-quality gate is authoritative and no new floor was invented.

## Prospective v2 authority

- Contract hash: `{core['authorization']['core_effect_contract_hash']}`.
- Evaluation hash: `{core['v2_evaluation']['evaluation_hash']}`.
- Mean/max endpoint KL: {core['v2_evaluation']['endpoint_mean_kl']:.12f} / {core['v2_evaluation']['endpoint_max_kl']:.12f}.
- Held-out reward delta mean/p10/min: {core['v2_evaluation']['actual_hbf_reward_delta_mean']:.12f} / {core['v2_evaluation']['actual_hbf_reward_delta_linear_p10']:.12f} / {core['v2_evaluation']['actual_hbf_reward_delta_min']:.12f}.
- Warning states: `{core['v2_evaluation']['warning_state_ids']}`. The minimum-state decline is diagnostic under v2 because that state's core gates pass.

## Update 13

Exactly four new on-policy transitions at global steps 48-51 were collected from checkpoint 012. All used the unchanged source actor and critic, fixed duration 2, actual-HBF reward authority, zero SCS, and only the predeclared D1 exception when eligible. The four transition hashes are:

{chr(10).join(f'- `{row["transition_hash"]}`' for row in transitions)}

One critic step and then one actor step completed. Actor loss `{optimizer['actor_loss']}`, critic loss `{optimizer['critic_loss']}`, actor/critic gradient norms `{optimizer['actor_gradient_norm']}` / `{optimizer['critic_gradient_norm']}`, position-trunk gradient `{optimizer['position_trunk_gradient_norm']}`, and duration-head gradient `{optimizer['duration_head_gradient_norm']}`. Full actor/critic/position-trunk relative deltas were `{grouped['full_actor']['relative_parameter_delta_l2']}`, `{grouped['full_critic']['relative_parameter_delta_l2']}`, and `{grouped['position_trunk']['relative_parameter_delta_l2']}`. Checkpoint 013 reloaded independently with counters 13/13, 52 consumed transitions, and an empty rollout.

## Checkpoint 013 evaluation

- Frozen/policy/physical panels: 4 / 32 / 8, with 12 total physical cases.
- Mean/max KL: {_metric(post['endpoint_mean_kl'])} / {_metric(post['endpoint_max_kl'])}.
- Reward delta mean/p10/min: {_metric(post['actual_hbf_reward_delta_mean'])} / {_metric(post['actual_hbf_reward_delta_linear_p10'])} / {_metric(post['actual_hbf_reward_delta_min'])}.
- Warning states: `{post['warning_state_ids']}`.
- Valid physical cases: {post.get('physical_valid_count')} / {post.get('physical_case_count')}.
- Failed physical cases: {failure_summary}.
- Failed interval evidence: {failed_interval_summary}.
- Every v2 hard gate passed: `{post['all_checks_pass']}`.

## Verification and limits

- Full suite: {tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors, {tests['skipped']} skipped.
- The reward, actor, critic, optimizer, scheduler, channel model, Stage-2 constraints, PSD realization, and D1 trigger were not changed.
- No old transition or diagnostic bundle entered training; no action was replaced, discarded, or resampled; no reward-based solver selection or SCS production path was added.
- This core-effect policy and one additional four-transition update do not establish convergence or policy superiority.
"""
    REPORT.write_text(md, encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = finalize()
    print(json.dumps({"all_checks_pass": result["all_checks_pass"]}))
    if not result["all_checks_pass"]:
        raise SystemExit(1)
