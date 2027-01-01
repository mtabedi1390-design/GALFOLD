"""Summarize a pulled Kaggle kernel backup without exposing its content.

This repository and its Actions logs/artifacts are public, so before any
`kaggle kernels push` the existing target kernel is pulled for content
preservation, but only a STRUCTURAL summary may leave the runner: file
names, sizes, SHA-256 hashes, kernel type/title/privacy flags, and code
line or notebook cell counts. Notebook source is never printed or
uploaded.

Exit codes: 0 summary written, 1 invalid/empty backup directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(directory: Path) -> Dict[str, Any]:
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"backup directory is empty: {directory}")

    metadata_path = directory / "kernel-metadata.json"
    metadata: Dict[str, Any] = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    code_name = metadata.get("code_file")
    code_path = directory / code_name if code_name else None
    if code_path is None or not code_path.is_file():
        candidates = [p for p in files
                      if p.suffix in {".py", ".ipynb"}
                      and p.name != "kernel-metadata.json"]
        code_path = candidates[0] if candidates else None

    structure: Dict[str, Any] = {
        "code_file": code_path.name if code_path else None,
        "code_bytes": code_path.stat().st_size if code_path else None,
        "code_sha256": _sha256(code_path) if code_path else None,
        "code_lines": None,
        "notebook_cells": None,
        "notebook_code_cells": None,
    }
    if code_path is not None:
        if code_path.suffix == ".ipynb":
            notebook = json.loads(code_path.read_text(encoding="utf-8"))
            cells = notebook.get("cells", [])
            structure["notebook_cells"] = len(cells)
            structure["notebook_code_cells"] = sum(
                1 for c in cells if c.get("cell_type") == "code"
            )
        else:
            text = code_path.read_text(encoding="utf-8", errors="replace")
            structure["code_lines"] = len(text.splitlines())

    return {
        "backup_directory_files": [
            {"name": str(p.relative_to(directory)), "bytes": p.stat().st_size,
             "sha256": _sha256(p)}
            for p in files
        ],
        "kernel_id": metadata.get("id"),
        "title": metadata.get("title"),
        "kernel_type": metadata.get("kernel_type"),
        "language": metadata.get("language"),
        "is_private": metadata.get("is_private"),
        "dataset_sources": metadata.get("dataset_sources", []),
        "structure": structure,
        "note": "structural summary only; kernel source content is never "
                "printed or uploaded from this public repository",
    }


def _notice(title: str, body: str, limit: int = 3800) -> None:
    """GitHub Actions annotation on stderr (stdout stays the structural JSON summary)."""
    body = " ".join(str(body).split())[:limit]
    print(f"::notice title={title}::{body}", file=sys.stderr, flush=True)


def replaced_run_notices(kernel_id, prefix: str = "Replaced kernel") -> None:
    """Best-effort evidence of the latest persisted version of a kernel.

    Before a push this is the version about to be replaced; after a terminal
    failure status it is the run that just failed. The Actions job log needs
    sign-in, so without this the failure cause of a remote run would be
    unreadable from outside GitHub. Uses the same official CLI and credential
    the enclosing workflow step already uses, for the same kernel; every
    failure is swallowed (diagnostics never fail a step).
    """
    import os
    import subprocess
    import tempfile

    if not kernel_id or not os.environ.get("KAGGLE_API_TOKEN"):
        return  # not on the control-plane runner (e.g. unit tests)
    kernel = str(kernel_id)

    def run(cmd, timeout):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except Exception:
            return None

    r = run(["kaggle", "kernels", "status", kernel], 90)
    if r is not None:
        _notice(f"{prefix}: status", (r.stdout + r.stderr)[:1000])
    r = run(["kaggle", "kernels", "logs", kernel], 180)
    if r is not None and r.stdout.strip():
        _notice(f"{prefix}: log tail", r.stdout[-3800:])
    with tempfile.TemporaryDirectory(prefix="replaced-kernel-") as tmp:
        run(["kaggle", "kernels", "output", kernel, "--path", tmp, "--force",
             "--file-pattern", r"(failure\.txt|runtime_report\.json)"], 240)
        failure = Path(tmp) / "failure.txt"
        if failure.is_file():
            _notice(f"{prefix}: failure.txt", failure.read_text(encoding="utf-8", errors="replace")[:3800])
        report_path = Path(tmp) / "runtime_report.json"
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                train = report.get("geolift_train") or {}
                acq = report.get("direct_tng_acquisition") or {}
                _notice(f"{prefix}: report", json.dumps({
                    "status": report.get("status"), "failure": (report.get("failure") or "")[:1200],
                    "requested_commit": report.get("requested_commit"),
                    "gpus": [g.get("name") for g in (report.get("gpus") or [])], "ram_gib": report.get("ram_gib"),
                    "secret_probe": report.get("kaggle_notebook_secret_TNG_API_KEY"),
                    "acquisition": {k: acq.get(k) for k in ("requested", "acquired", "failed", "elapsed_s",
                                                            "validation_passed", "failure_classes", "validation_problems")},
                    "train": {k: train.get(k) for k in ("steps", "stopped", "wall_s", "gpu_mem_max_mb", "epochs_done")},
                }, default=str))
            except Exception:
                pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        summary = summarize(args.dir)
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Trailing newline so `cat` output ends a line cleanly (workflow
        # commands such as ::notice:: are only parsed at line starts).
        args.out.write_text(text + "\n", encoding="utf-8")
    try:
        replaced_run_notices(summary.get("kernel_id"))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
