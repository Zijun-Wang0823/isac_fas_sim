from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable


CRITICAL_IMPLEMENTATION_FILES = (
    "solvers/hbf_full_covariance.py",
    "solvers/hbf_grouped_ttd.py",
    "solvers/codeword_gap.py",
    "solvers/hbf_communication_preservation.py",
    "core/rate_domain.py",
    "policies/continuous_top_policy.py",
    "train/continuous_stage1_common.py",
    "train/train_continuous_layer1.py",
    "envs/protocol_env.py",
    "diagnostics/layer1_five_update_smoke.py",
)


def collect_source_implementation_hashes(
    root: Path | str,
    *,
    critical_files: Iterable[str] = CRITICAL_IMPLEMENTATION_FILES,
) -> dict[str, Any]:
    """Return deterministic worktree and critical-file implementation identity."""

    repository = Path(root).resolve()
    records = [_file_record(repository, relative) for relative in critical_files]
    by_path = {record["relative_path"]: record for record in records}
    tracked_diff = _git_bytes(
        repository, "diff", "--binary", "--no-ext-diff", "--"
    )
    tracked_diff_hash = hashlib.sha256(tracked_diff).hexdigest()
    untracked_output = _git_bytes(
        repository, "ls-files", "--others", "--exclude-standard", "-z"
    )
    untracked_paths = sorted(
        path.decode("utf-8")
        for path in untracked_output.split(b"\0")
        if path
    )
    untracked_records = [
        _file_record(repository, relative)
        for relative in untracked_paths
        if (repository / relative).is_file()
    ]
    untracked_manifest_hash = _json_hash(untracked_records)
    source_tree_hash = _json_hash(
        {
            "tracked_diff_hash": tracked_diff_hash,
            "untracked_file_manifest_hash": untracked_manifest_hash,
            "critical_files": records,
        }
    )
    critical_solver_file_hash = _json_hash(
        [
            by_path["solvers/hbf_full_covariance.py"],
            by_path["solvers/hbf_grouped_ttd.py"],
        ]
    )
    return {
        "schema_version": "source_implementation_identity_v1",
        "source_tree_hash": source_tree_hash,
        "tracked_diff_hash": tracked_diff_hash,
        "untracked_file_manifest_hash": untracked_manifest_hash,
        "critical_solver_file_hash": critical_solver_file_hash,
        "trainer_file_hash": by_path["train/continuous_stage1_common.py"]["sha256"],
        "policy_file_hash": by_path["policies/continuous_top_policy.py"]["sha256"],
        "environment_file_hash": by_path["envs/protocol_env.py"]["sha256"],
        "critical_files": records,
        "untracked_file_count": len(untracked_records),
        "untracked_files": untracked_records,
    }


def _file_record(root: Path, relative_path: str) -> dict[str, Any]:
    normalized = str(relative_path).replace("\\", "/")
    path = root / normalized
    if not path.is_file():
        raise FileNotFoundError(f"implementation identity file is missing: {normalized}")
    return {
        "relative_path": normalized,
        "sha256": _file_sha256(path),
        "size_bytes": int(path.stat().st_size),
    }


def _git_bytes(root: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
