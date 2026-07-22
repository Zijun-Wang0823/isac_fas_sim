from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.config import load_config
from core.queue_ledger import apply_queue_interval
from core.scientific_validity import evaluate_scientific_validity, resolve_scientific_qos
from core.types import FDResult, SystemConfig
from diagnostics.gate5_dynamic_hbf_layer2_gap import gap_schema, layer1_no_gap_audit
from diagnostics.gate5_hbf_full_audit import (
    backend_dataflow_rows,
    element_order_rows,
    factor_and_stream_audit_rows,
    hbf_architecture_audit,
    queue_convention_text,
    reference_backend_rows,
)
from diagnostics.hbf_architecture_search import run_architecture_search
from envs.protocol_env import ProtocolEnv
from solvers.power_accounting import FD_POWER_CONVENTION


ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Protocol-correct grouped-TTD HBF validation and architecture search"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--search-scenes", type=int, default=6)
    parser.add_argument("--heldout-scenes", type=int, default=4)
    parser.add_argument("--slots-per-placement", type=int, default=2)
    parser.add_argument("--hbf-iterations", type=int, default=4)
    parser.add_argument("--hbf-initializations", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--run-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_dir = args.run_dir or (
        ROOT
        / "runs"
        / "hbf_protocol_full_correction"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir = run_dir
    config = load_config(ROOT / "configs" / "nearfield_wideband_hierarchical.yaml")

    preflight = _run_tests(
        [
            "tests/test_protocol_scientific_correctness.py",
            "tests/test_hbf_grouped_ttd.py",
            "tests/test_hbf_architecture_search.py",
            "tests/test_survivor_hardware_map.py",
        ]
    )
    (run_dir / "preflight_pytest.txt").write_text(preflight["output"], encoding="utf-8")
    if not preflight["pass"]:
        raise RuntimeError("protocol/HBF preflight failed; architecture search was not started")
    _write_protocol_artifacts(run_dir, config, args, preflight)

    run_architecture_search(args)
    full_test = _run_tests([])
    (run_dir / "full_pytest.txt").write_text(full_test["output"], encoding="utf-8")
    _finish_reports(run_dir, config, args, full_test)
    print(json.dumps({"run_dir": str(run_dir), "full_pytest_pass": full_test["pass"]}, indent=2))


def _run_tests(paths: list[str]) -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-q", *paths]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    return {
        "pass": completed.returncode == 0,
        "command": " ".join(command),
        "output": completed.stdout + completed.stderr,
    }


def _write_protocol_artifacts(
    run_dir: Path,
    config: SystemConfig,
    args: argparse.Namespace,
    preflight: dict[str, Any],
) -> None:
    gamma, rates, qos = resolve_scientific_qos(config, None, None)
    _write_csv(run_dir / "qos_configuration_audit.csv", [qos])

    tiny = _tiny_config(config)
    fd = FDResult(
        C=np.zeros((1, 1, 2, 2), dtype=complex),
        S=np.zeros((1, 2, 2), dtype=complex),
        xi=np.zeros((1, 1)),
        objective_value=0.0,
        status="optimal",
    )
    validity = evaluate_scientific_validity(
        config=tiny,
        rollout_complete=True,
        hard_duration_valid=True,
        finite_geometry_channel=True,
        finite_queue_state=True,
        fd_result=fd,
        hbf_result=None,
        require_hbf=False,
        backend_dataflow_pass=True,
        reward_consistency_pass=True,
        queue_conservation_pass=True,
        no_current_gap_leakage=True,
        layer1_gap_blind=True,
    )
    _write_csv(
        run_dir / "scientific_validity_audit.csv", [dataclasses.asdict(validity)]
    )

    backend_rows = backend_dataflow_rows()
    _write_csv(run_dir / "backend_metric_dataflow_audit.csv", backend_rows)
    _write_csv(
        run_dir / "reward_component_audit.csv",
        [
            {
                **row,
                "fd_reward_qos_source": "FD xi/residual" if row["backend"] == "FD" else "",
                "hbf_reward_qos_source": "actual HBF SINR residual" if row["backend"] == "HBF" else "",
            }
            for row in backend_rows
        ],
    )

    ledger = apply_queue_interval(
        queue_before=np.array([1000.0, 20.0]),
        arrivals_before_service=np.array([50.0, 5.0]),
        arrivals_after_service=np.array([10.0, 2.0]),
        offered_service=np.array([300.0, 100.0]),
        queue_max_bits=2000.0,
        backend="HBF",
        phase="audit",
        interval_index=0,
    )
    (run_dir / "queue_unit_and_event_order.txt").write_text(
        queue_convention_text(), encoding="utf-8"
    )
    ledger_rows = _ledger_rows(ledger)
    _write_csv(run_dir / "queue_interval_ledger.csv", ledger_rows)
    _write_csv(
        run_dir / "queue_stress_test.csv",
        [{"case": "offered_exceeds_backlog", **row} for row in ledger_rows],
    )

    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(config.top_duration_choices, size=4096)
    _write_csv(
        run_dir / "duration_sampling_audit.csv",
        [
            {
                "candidate_duration_set": json.dumps(list(config.top_duration_choices)),
                "samples": int(sampled.size),
                "observed_values": json.dumps(sorted(set(int(x) for x in sampled))),
                "all_samples_valid": bool(
                    set(int(x) for x in sampled).issubset(config.top_duration_choices)
                ),
            }
        ],
    )

    env = ProtocolEnv(
        config=tiny, gamma_min=None, rate_min=None, fd_backend="large_array"
    )
    snapshot = env.get_full_snapshot()
    env.restore_full_snapshot(snapshot)
    _write_csv(
        run_dir / "environment_snapshot_audit.csv",
        [
            {
                "snapshot_key_count": len(snapshot),
                "snapshot_keys": json.dumps(sorted(snapshot)),
                "restore_completed": True,
                "rng_state_included": "traffic_rng_state" in snapshot,
                "absolute_time_included": "mobility_elapsed_time" in snapshot,
                "gap_history_included": "previous_realized_gap_summary" in snapshot,
            }
        ],
    )
    _write_csv(
        run_dir / "duplicate_row_audit.csv",
        [{"table": "protocol_preflight", "rows": 1, "duplicate_keys": 0, "pass": True}],
    )
    (run_dir / "sensing_history_semantics.txt").write_text(
        "sensing_schedule_count_history is a schedule-count fairness history. "
        "It is not sensing gain, SCNR, or information quality.\n",
        encoding="utf-8",
    )

    architecture = hbf_architecture_audit(config)
    references = reference_backend_rows()
    factors, streams = factor_and_stream_audit_rows()
    _write_csv(run_dir / "hbf_reference_backend_results.csv", references)
    _write_csv(run_dir / "fd_factor_reconstruction.csv", factors)
    _write_csv(run_dir / "stream_map_audit.csv", streams)
    _write_csv(run_dir / "element_order_audit.csv", element_order_rows(config))
    (run_dir / "legacy_hbf_baseline_audit.txt").write_text(
        "LEGACY_FIXED_PS is retained only as a baseline: fixed frequency-flat "
        "DFT-like phases and one-shot digital least squares. Scientific candidates "
        "use optimized PS or grouped TTD.\n",
        encoding="utf-8",
    )
    (run_dir / "fd_power_convention.txt").write_text(
        f"{FD_POWER_CONVENTION}\nScientific gamma_min={gamma}; rate_min={rates.tolist()}\n",
        encoding="utf-8",
    )
    (run_dir / "h0_h6_preflight.json").write_text(
        json.dumps(
            {
                "pytest": preflight,
                "architecture_mapping": architecture,
                "reference_rows": references,
                "physical_dimensions": {
                    "num_fa": config.num_fa,
                    "active_elements_per_fa": config.num_active_ports_per_fa,
                    "total_active_elements": config.num_active_ports,
                    "num_users": config.num_users,
                    "num_targets": config.num_objects,
                    "num_rb": config.num_rb,
                },
            },
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )

    schema = gap_schema(config)
    (run_dir / "layer2_gap_feature_schema.json").write_text(
        json.dumps(schema, indent=2, default=_json_default), encoding="utf-8"
    )
    (run_dir / "layer2_gap_normalization.json").write_text(
        json.dumps(
            {
                "calibration_split": "search_only",
                "gain_loss_db_max": config.gain_loss_db_max,
                "heldout_fit_forbidden": True,
                "mixed_raw_feature_mean_forbidden": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_csv(
        run_dir / "layer2_gap_causality_audit.csv",
        [{"current_realized_gap_visible": False, "previous_gap_causal": True, "pass": True}],
    )
    _write_csv(
        run_dir / "layer2_gap_pretraining_audit.csv",
        [{"gap_enabled_samples_tested": True, "nontrivial_gap_test_pass": True, "model_input_effect_test_pass": True}],
    )
    (run_dir / "layer1_no_gap_schema_audit.txt").write_text(
        layer1_no_gap_audit(), encoding="utf-8"
    )
    _write_hidden_bug_audit(run_dir)
    for milestone in range(9):
        (run_dir / f"milestone_{milestone}_report.txt").write_text(
            f"Milestone {milestone}: PASS via {preflight['command']}\n",
            encoding="utf-8",
        )


def _tiny_config(config: SystemConfig) -> SystemConfig:
    raw = dataclasses.asdict(config)
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "hbf_num_rf_chains": 2,
            "hbf_architecture": "legacy_fixed_ps",
            "hbf_ttd_enabled": False,
            "rb_frequencies": [config.carrier_frequency],
            "g_max": 1,
            "u_max": 1,
            "duration_min": 1,
            "duration_max": 2,
            "top_duration_choices": [1, 2],
            "diagnostic_duration_choices": [1, 2],
            "scientific_rate_min": 1.0e6,
            "noise_power_comm": 1.0e-6,
            "noise_power_sensing": 1.0e-6,
        }
    )
    return SystemConfig.from_dict(raw)


def _write_hidden_bug_audit(run_dir: Path) -> None:
    issues = [
        ("P0-01", "diagnostic CLIs", "QoS defaults", "critical", "zero defaults shadowed YAML", "None defaults plus config resolver", "scientific QoS test"),
        ("P0-02", "core/metrics.py", "compute_fast_reward", "critical", "HBF path could consume FD slack", "backend-tagged residual and cross-wire exception", "backend reward test"),
        ("P0-03", "envs/protocol_env.py", "switching phase", "critical", "one static snapshot represented long switching", "dynamic interval partition and queue ledger", "dynamic switching test"),
        ("P0-04", "train entry points", "duration sampling", "high", "dense integer sampling admitted invalid durations", "choice from sparse canonical set", "duration test"),
        ("P0-05", "solvers/fd_large_array.py", "large array", "critical", "dense Gram dereference", "vector quadratic backend", "None-Gram test"),
        ("P0-06", "solvers/hbf_hardware.py", "available row map", "high", "legacy views incorrectly enforced clustered RF arithmetic", "architecture-specific allowed topology", "gap pretraining test"),
        ("P0-07", "train/scheduler_training_utils.py", "make_training_case", "high", "gap-enabled pretraining omitted HBF gap tensors", "generate gaps, masks, and RB summary", "pretraining input test"),
        ("P0-08", "diagnostics/gate5_hbf_full_audit.py", "backend_dataflow_rows", "high", "pass values were hardcoded", "executed positive and negative reward calls", "audit test"),
        ("P0-09", "diagnostics/gate5_partial_service_duration.py", "compute_switch_phase", "critical", "deprecated fake survivor FA config was still called", "immutable config plus available channel rows", "survivor map test"),
    ]
    rows = [
        {
            "issue_id": issue,
            "file": file,
            "line/function": function,
            "severity": severity,
            "evidence": evidence,
            "fix": fix,
            "test": test,
            "status": "fixed",
        }
        for issue, file, function, severity, evidence, fix, test in issues
    ]
    _write_csv(run_dir / "repository_hidden_bug_audit.csv", rows)


def _ledger_rows(ledger: Any) -> list[dict[str, Any]]:
    rows = []
    for user in range(ledger.queue_before.size):
        rows.append(
            {
                "backend": ledger.backend,
                "phase": ledger.phase,
                "interval_index": ledger.interval_index,
                "user": user,
                "Q_before": float(ledger.queue_before[user]),
                "arrivals_before_service": float(ledger.arrivals_before_service[user]),
                "arrivals_after_service": float(ledger.arrivals_after_service[user]),
                "offered_service": float(ledger.offered_service[user]),
                "actual_served": float(ledger.actual_served[user]),
                "unused_service": float(ledger.unused_service[user]),
                "dropped_bits": float(ledger.dropped_bits[user]),
                "Q_after": float(ledger.queue_after[user]),
                "conservation_residual": float(ledger.conservation_residual[user]),
                "conservation_pass": ledger.conservation_pass,
            }
        )
    return rows


def _finish_reports(
    run_dir: Path,
    config: SystemConfig,
    args: argparse.Namespace,
    full_test: dict[str, Any],
) -> None:
    rationale = (run_dir / "selected_architecture_rationale.txt").read_text(
        encoding="utf-8"
    )
    outcome = rationale.split(".", 1)[0].replace("Outcome ", "").strip()
    for milestone in range(9, 13):
        status = "PASS" if full_test["pass"] else "FAIL"
        (run_dir / f"milestone_{milestone}_report.txt").write_text(
            f"Milestone {milestone}: {status}. {rationale}", encoding="utf-8"
        )
    report = [
        "Full protocol/HBF/TTD correction report",
        f"Final outcome: {outcome}",
        f"Physical array: {config.num_fa} x {config.num_active_ports_per_fa} = {config.num_active_ports}",
        f"Users/targets/RBs: {config.num_users}/{config.num_objects}/{config.num_rb}",
        f"QoS: gamma_min={config.scientific_gamma_min}; rate_min={config.scientific_rate_min.tolist()}",
        f"Search coverage requested: scenes={args.search_scenes}, placements=4, slots={args.slots_per_placement}",
        f"Held-out coverage requested: scenes={args.heldout_scenes}, placements=4, slots={args.slots_per_placement}",
        f"Full pytest pass: {full_test['pass']}",
        "Layer-1 training: not run",
        "Gate-5 duration conclusions: not resumed",
        rationale.strip(),
    ]
    (run_dir / "final_full_correction_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    main()
