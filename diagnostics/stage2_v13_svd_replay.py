from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from diagnostics import stage2_v12_exact_replay as replay
from solvers.hbf_communication_preservation import (
    resolve_hbf_algorithm_config,
    scaled_identity_v13_hbf_config,
)


def activate_v13(env: Any) -> None:
    mode = scaled_identity_v13_hbf_config()
    resolved, metadata = resolve_hbf_algorithm_config(
        mode,
        use_hbf=env.use_hbf,
        layer2_gap_input_mode=env.config.layer2_gap_input_mode,
        system_config=env.config,
        realized_gap_schema_version=env.realized_gap_schema_version,
    )
    env.hbf_preservation_config = resolved
    env.hbf_algorithm_metadata = metadata
    env.hbf_algorithm_hash = metadata["effective_hbf_algorithm_hash"]
    env.hbf_mode_source = metadata["hbf_mode_source"]
    env.canonical_hbf_algorithm_mode = metadata["canonical_hbf_algorithm_mode"]


def run(output: Path) -> dict[str, Any]:
    original = replay.activate_v12
    replay.activate_v12 = activate_v13
    try:
        payload = replay.run_exact_replay(output)
    finally:
        replay.activate_v12 = original
    payload["schema_version"] = "stage2_v13_historical_svd_replay_v1"
    output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run(args.output.resolve())
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "all_checks_pass": payload["all_checks_pass"],
                "reward": payload["reward"],
                "wall_seconds": payload["wall_seconds"],
            }
        )
    )
    if not payload["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
