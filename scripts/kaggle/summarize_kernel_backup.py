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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
