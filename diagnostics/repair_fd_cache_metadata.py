from __future__ import annotations

import argparse
import csv
import gc
import hashlib
from pathlib import Path

import numpy as np

from diagnostics.hbf_architecture_search import (
    _build_dataset,
    _scientific_search_config,
    _survivor_validation,
    _write_csv,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild deterministic FD cache metadata for a completed HBF run"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--search-scenes", type=int, default=6)
    parser.add_argument("--heldout-scenes", type=int, default=4)
    parser.add_argument("--slots-per-placement", type=int, default=2)
    parser.add_argument("--hbf-iterations", type=int, default=4)
    parser.add_argument("--hbf-initializations", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_dir = args.run_dir.resolve()
    cache_dir = run_dir / "fd_target_cache"
    before = {path.name: _w_fd_hash(path) for path in cache_dir.glob("*.npz")}
    config = _scientific_search_config(args)
    families = ("clustered", "random", "sparse_local", "wide_reselection")

    search = _build_dataset(
        config,
        cache_dir,
        split="search",
        scene_seeds=range(args.seed, args.seed + args.search_scenes),
        placement_families=families,
        slots=args.slots_per_placement,
    )
    del search
    gc.collect()
    heldout = _build_dataset(
        config,
        cache_dir,
        split="heldout",
        scene_seeds=range(
            args.seed + 1000, args.seed + 1000 + args.heldout_scenes
        ),
        placement_families=families,
        slots=args.slots_per_placement,
    )

    rows = []
    for path in sorted(cache_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            rows.append(
                {
                    "cache_file": path.name,
                    "w_fd_identical_to_evaluated_cache": before.get(path.name)
                    == _array_hash(data["W_fd"]),
                    "stream_map_present": "stream_map_json" in keys,
                    "column_slices_present": "column_slices_json" in keys,
                    "element_map_present": all(
                        key in keys
                        for key in (
                            "element_fa",
                            "element_branch",
                            "element_candidate_port",
                            "element_full_flat_index",
                            "element_cluster",
                            "element_ttd_group",
                        )
                    ),
                    "element_rows": int(data["element_fa"].size),
                    "qos_present": all(
                        key in keys
                        for key in ("scientific_gamma_min", "scientific_rate_min")
                    ),
                }
            )
    _write_csv(run_dir / "fd_cache_metadata_audit.csv", rows)

    with (run_dir / "architecture_heldout_validation.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        heldout_summary = list(csv.DictReader(handle))
    fallback = max(
        heldout_summary,
        key=lambda row: (
            float(row["median_rate_ratio"]),
            float(row["median_sensing_ratio"]),
        ),
    )
    survivor = _survivor_validation(heldout[0], fallback, config, args)
    _write_csv(run_dir / "hbf_survivor_metrics.csv", survivor)
    _write_csv(run_dir / "survivor_hardware_map_audit.csv", survivor)
    print(
        f"repaired {len(rows)} cache files; survivor fallback={fallback['name']}"
    )


def _w_fd_hash(path: Path) -> str:
    with np.load(path, allow_pickle=False) as data:
        return _array_hash(data["W_fd"])


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


if __name__ == "__main__":
    main()
