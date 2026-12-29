"""Verify that an on-demand job persisted its outputs before terminating.

The lifecycle promise is "never terminate a job before its outputs are
safely persisted". This checks that promise against the downloaded
artifacts, from outside the kernel:

  * ``job_report.json`` exists and reached a terminal status;
  * every checkpoint listed in the report exists on disk with the exact
    recorded size and SHA-256 (so a truncated or half-written upload is
    caught, not trusted);
  * the report itself claims verified persistence and a final checkpoint;
  * the reported commit matches the commit we asked for;
  * ``failure.txt`` exists when the status is ``failed``.

Exit codes: 0 verified, 1 verification failed, 2 unreadable input.
Prints a JSON verdict (``passed`` + ``reasons``) to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

VALID_STATUSES = {"completed", "timeout", "cancelled", "failed"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find(root: Path, name: str) -> Optional[Path]:
    if not root.exists():
        return None
    for path in root.rglob(name):
        if path.is_file():
            return path
    return None


def verify(
    output_dir: Path,
    *,
    expected_commit: Optional[str] = None,
    allow_statuses: Optional[List[str]] = None,
) -> Dict[str, Any]:
    reasons: List[str] = []
    output_dir = Path(output_dir)

    report_path = _find(output_dir, "job_report.json")
    if report_path is None:
        return {
            "passed": False,
            "reasons": ["job_report.json not found in downloaded outputs"],
            "status": None,
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"passed": False, "reasons": [f"unreadable job_report: {exc}"]}

    status = report.get("status")
    allowed = set(allow_statuses or VALID_STATUSES)
    if status not in VALID_STATUSES:
        reasons.append(f"job status {status!r} is not terminal")
    elif status not in allowed:
        reasons.append(f"job status {status!r} not in allowed {sorted(allowed)}")

    persistence = report.get("persistence") or {}
    if persistence.get("verified") is not True:
        reasons.append("report does not claim verified persistence")

    final = report.get("final_checkpoint") or {}
    if not final:
        reasons.append("report has no final checkpoint entry")

    checked = 0
    for entry in report.get("checkpoints") or []:
        name = entry.get("path")
        if not name:
            reasons.append("checkpoint entry without a path")
            continue
        path = _find(output_dir, name)
        if path is None:
            reasons.append(f"checkpoint listed but not downloaded: {name}")
            continue
        checked += 1
        if path.stat().st_size != entry.get("bytes"):
            reasons.append(f"checkpoint size mismatch: {name}")
        if _sha256(path) != entry.get("sha256"):
            reasons.append(f"checkpoint sha256 mismatch: {name}")

    if final:
        final_path = _find(output_dir, final.get("path", ""))
        if final_path is None:
            reasons.append("final checkpoint file missing from outputs")
        elif _sha256(final_path) != final.get("sha256"):
            reasons.append("final checkpoint content does not match its hash")

    verification = report.get("checkpoint_verification") or {}
    if verification.get("all_readable") is not True:
        reasons.append("report records unreadable checkpoints")

    commit = report.get("commit")
    if expected_commit:
        if commit is None:
            reasons.append("report does not record the commit it ran")
        elif commit != expected_commit:
            reasons.append(f"report commit {commit} != expected {expected_commit}")

    failure_present = _find(output_dir, "failure.txt") is not None
    if status == "failed" and not failure_present:
        reasons.append("status is failed but failure.txt is missing")
    if status in {"completed", "timeout"} and failure_present:
        reasons.append(f"status is {status} but failure.txt is present")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "status": status,
        "job_id": report.get("job_id"),
        "steps_completed": report.get("steps_completed"),
        "wall_seconds": report.get("wall_seconds"),
        "gpu_seconds": report.get("gpu_seconds"),
        "checkpoints_checked": checked,
        "final_checkpoint_sha256": final.get("sha256"),
        "persistence_verified": persistence.get("verified") is True,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument(
        "--allow-status",
        action="append",
        default=None,
        help="Status treated as acceptable (repeatable). Default: any terminal",
    )
    args = parser.parse_args(argv)

    if not args.output_dir.exists():
        print(json.dumps({"passed": False, "reasons": ["output dir missing"]}))
        return 2
    result = verify(
        args.output_dir,
        expected_commit=args.expected_commit,
        allow_statuses=args.allow_status,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
