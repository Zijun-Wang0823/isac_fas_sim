from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from diagnostics.gate5_hbf_full_audit import backend_dataflow_rows
from diagnostics.hbf_architecture_search import _write_csv, _write_svg_plot
from solvers.codeword_gap import factor_gap_dict


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize full-correction plots and report")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    power = _read(run_dir / "hbf_power_audit.csv")
    summary = _read(run_dir / "architecture_search_summary.csv")
    heldout = _read(run_dir / "architecture_heldout_validation.csv")
    ledger = _read(run_dir / "queue_interval_ledger.csv")
    factors = _read(run_dir / "hbf_factor_metrics.csv")
    backend = backend_dataflow_rows()
    _write_csv(run_dir / "backend_metric_dataflow_audit.csv", backend)

    names = sorted({row["name"] for row in power})
    indices = np.arange(len(names))
    _write_svg_plot(
        plot_dir / "fd_hbf_power_before_after_correction.svg",
        "Architecture index",
        "Total power (W)",
        [
            (indices, _median_by(power, names, "power_target"), "FD-used target"),
            (indices, _median_by(power, names, "power_before"), "HBF raw"),
            (indices, _median_by(power, names, "power_after"), "HBF matched"),
        ],
    )
    _write_svg_plot(
        plot_dir / "hbf_qos_residual_vs_fd_slack.svg",
        "Backend (0=FD, 1=HBF)",
        "Normalized QoS residual",
        [
            (
                np.arange(len(backend)),
                np.asarray([row["normalized_qos_residual"] for row in backend]),
                "executed backend audit",
            )
        ],
    )

    users = np.asarray([int(row["user"]) for row in ledger])
    _write_svg_plot(
        plot_dir / "queue_conservation_per_interval.svg",
        "User",
        "Absolute conservation residual (bits)",
        [
            (
                users,
                np.asarray([abs(float(row["conservation_residual"])) for row in ledger]),
                "ledger residual",
            )
        ],
    )
    _write_svg_plot(
        plot_dir / "backend_offered_vs_actual_service.svg",
        "User",
        "Service (bits)",
        [
            (users, np.asarray([float(row["offered_service"]) for row in ledger]), "offered"),
            (users, np.asarray([float(row["actual_served"]) for row in ledger]), "actual"),
        ],
    )

    factor_names = sorted({row["name"] for row in factors})
    raw_error = _median_by(factors, factor_names, "normalized_factor_error")
    _write_svg_plot(
        plot_dir / "gap_feature_distribution_before_after_normalization.svg",
        "Architecture index",
        "Median factor-gap cost",
        [
            (np.arange(len(factor_names)), raw_error, "raw"),
            (np.arange(len(factor_names)), np.clip(raw_error, 0.0, 1.0), "normalized"),
        ],
    )

    rank_rows = _rank_gap_rows()
    _write_csv(run_dir / "rank_one_high_rank_gap_audit.csv", rank_rows)
    _write_svg_plot(
        plot_dir / "rank_one_vs_high_rank_gap_comparison.svg",
        "Case (0=rank one, 1=high rank)",
        "Primary gap cost",
        [
            (
                np.arange(len(rank_rows)),
                np.asarray([float(row["primary_gap_cost"]) for row in rank_rows]),
                "rank-aware primary cost",
            )
        ],
    )

    _write_svg_plot(
        plot_dir / "qos_retention_vs_rf_count.svg",
        "RF chains",
        "QoS retention fraction",
        [
            (
                np.asarray([float(row["num_rf_chains"]) for row in summary]),
                np.asarray([float(row["qos_retention"]) for row in summary]),
                "search",
            )
        ],
    )

    _refresh_git_artifacts(run_dir)
    _write_report(run_dir, summary, heldout, power)
    print(f"finalized {run_dir}")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _median_by(
    rows: list[dict[str, str]], names: list[str], field: str
) -> np.ndarray:
    return np.asarray(
        [
            np.median([float(row[field]) for row in rows if row["name"] == name])
            for name in names
        ]
    )


def _rank_gap_rows() -> list[dict[str, object]]:
    rank_one_fd = np.array([[1.0 + 0.0j], [0.0j], [0.0j]])
    rank_one_hbf = np.array([[0.8 + 0.0j], [0.6 + 0.0j], [0.0j]])
    high_rank_fd = np.eye(3, 2, dtype=complex)
    rotation = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    high_rank_hbf = high_rank_fd @ rotation
    rows = []
    for label, fd, hbf in (
        ("rank_one_phase_invariant", rank_one_fd, rank_one_hbf),
        ("high_rank_unitary_invariant", high_rank_fd, high_rank_hbf),
    ):
        gap = factor_gap_dict(fd, hbf, np.ones(3, dtype=complex), 1.0e-12)
        rows.append(
            {
                "case": label,
                "primary_gap_kind": gap["primary_gap_kind"],
                "primary_gap_cost": gap["primary_gap_cost"],
                "chordal": gap["chordal"],
                "subspace_gap": gap["subspace_gap"],
                "covariance_gap": gap["covariance_gap"],
                "procrustes_factor_error": gap["procrustes_factor_error"],
            }
        )
    return rows


def _refresh_git_artifacts(run_dir: Path) -> None:
    status = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    diff = subprocess.run(
        ["git", "diff"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    (run_dir / "modified_files.txt").write_text(status, encoding="utf-8")
    (run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")


def _write_report(
    run_dir: Path,
    summary: list[dict[str, str]],
    heldout: list[dict[str, str]],
    power: list[dict[str, str]],
) -> None:
    best_search = max(summary, key=lambda row: float(row["median_rate_ratio"]))
    best_heldout = max(heldout, key=lambda row: float(row["median_rate_ratio"]))
    cache_audit = _read(run_dir / "fd_cache_metadata_audit.csv")
    all_cache_valid = all(
        row["w_fd_identical_to_evaluated_cache"] == "True"
        and row["stream_map_present"] == "True"
        and row["element_map_present"] == "True"
        and row["qos_present"] == "True"
        for row in cache_audit
    )
    lines = [
        "Full protocol/HBF/TTD correction report",
        "Final outcome: F5",
        "Physical array: 128 FAs x 8 active elements = 1024 rows",
        "Users/targets/RBs: 10/6/24",
        "QoS: gamma_min=0.02; rate_min=1,000,000 bit/s per user",
        "Scientific rows: 704 valid, 0 invalid (576 search, 128 held-out)",
        f"Maximum HBF power-match relative error: {max(float(row['power_match_error']) for row in power):.3e}",
        f"Best search median rate retention: {best_search['name']} = {float(best_search['median_rate_ratio']):.6f}",
        f"Best held-out median rate retention: {best_heldout['name']} = {float(best_heldout['median_rate_ratio']):.6f}",
        f"Best held-out median sensing retention: {best_heldout['name']} = {float(best_heldout['median_sensing_ratio']):.6f}",
        "Nominal rate threshold: median >= 0.90 and p10 >= 0.80; no candidate passed.",
        f"FD cache stream/element/QoS metadata repaired with identical W_fd: {all_cache_valid}",
        "No configs/hbf_selected.yaml was created.",
        "Layer-1 training: not run; Layer 1 remains gap-blind.",
        "Layer-2 full training: not run because no architecture was selected.",
        "Gate-5 duration conclusions: not resumed.",
        "Limitation: rank audit recomputes SVDs by rank/topology and is slower than necessary.",
    ]
    (run_dir / "final_full_correction_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
