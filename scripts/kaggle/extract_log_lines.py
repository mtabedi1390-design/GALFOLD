"""Extract plain-text lines from a Kaggle kernel log for annotations.

`kaggle kernels logs` returns the session log as a stream of JSON events
(IOPub/papermill), where each event carries a ``data`` field with escaped
newlines. Workflow artifacts (full logs) are not always reachable, so the
runner needs a bounded, readable excerpt it can emit as a status
annotation.

This module turns that stream back into lines and filters them:

    python scripts/kaggle/extract_log_lines.py --path log.txt \\
        --pattern '[galfold-job]' --max-chars 3000

Exit codes: 0 lines printed (possibly none), 2 unreadable input.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional

_DATA_RE = re.compile(r'"data"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)


def decode_stream(raw: str) -> List[str]:
    """Return the log as plain lines, whether it is JSON events or text."""
    lines: List[str] = []
    events = _DATA_RE.findall(raw)
    if events:
        for chunk in events:
            try:
                text = json.loads('"' + chunk + '"')
            except json.JSONDecodeError:  # pragma: no cover - malformed event
                text = chunk
            lines.extend(text.splitlines())
        return lines
    return raw.splitlines()


def extract(
    raw: str, pattern: Optional[str] = None, max_chars: int = 3000
) -> str:
    """Join matching lines into one bounded annotation-safe string."""
    lines = decode_stream(raw)
    if pattern:
        lines = [line for line in lines if pattern in line]
    # Collapse whitespace so GitHub annotations keep a single line.
    text = " | ".join(line.strip() for line in lines if line.strip())
    if len(text) > max_chars:
        text = "…" + text[-max_chars:]
    return text


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--pattern", default=None)
    parser.add_argument("--max-chars", type=int, default=3000)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        raw = args.path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"unreadable kernel log: {exc}", file=sys.stderr)
        return 2
    print(extract(raw, args.pattern, args.max_chars))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
