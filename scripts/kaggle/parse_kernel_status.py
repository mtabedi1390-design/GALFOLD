"""Parse `kaggle kernels status` output into a normalized run state.

The Kaggle CLI has shipped the same status line in different spellings
across versions, for example:

    user/kernel has status "KernelWorkerStatus.COMPLETE"
    user/kernel has status "complete"

plus an optional second line on failure:

    Failure message: "..."

This module normalizes all observed forms to one of the states below and
is the single authority the GitHub Actions polling loop switches on, so
that workflow control flow is unit-testable instead of opaque shell
prose.

States:
    complete   - remote run finished successfully (terminal, success)
    error      - remote run failed (terminal, failure)
    cancelled  - remote run was cancelled (terminal, failure)
    queued     - accepted, not started yet (non-terminal)
    running    - executing (non-terminal)
    unknown    - output not recognized (non-terminal; polling continues
                 until the bounded attempt budget is exhausted, then the
                 workflow fails closed)

Exit codes (when run as a CLI):
    0 state printed (any state) - the workflow inspects the printed word
    2 usage error

Never prints credentials; only the CLI stdout passed to it.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Tuple

TERMINAL_SUCCESS = {"complete"}
TERMINAL_FAILURE = {"error", "cancelled"}
NON_TERMINAL = {"queued", "running", "unknown"}

_STATUS_RE = re.compile(r'has status "([^"]+)"', re.IGNORECASE)
_FAILURE_RE = re.compile(r'Failure message: "(.*)"', re.IGNORECASE)

# keyword fallbacks for CLI variants that omit the `has status "..."` form
_KEYWORDS = (
    ("cancel", "cancelled"),
    ("error", "error"),
    ("fail", "error"),
    ("complete", "complete"),
    ("success", "complete"),
    ("running", "running"),
    ("run", "running"),
    ("queue", "queued"),
    ("pending", "queued"),
    ("submit", "queued"),
    ("saving", "queued"),
    ("starting", "queued"),
)


def normalize_status_token(token: str) -> str:
    """`KernelWorkerStatus.COMPLETE` / `COMPLETE` / `complete` -> `complete`."""
    word = token.strip().split(".")[-1].strip().lower()
    # explicit mappings (handles plurals like "errors", "failures")
    if word in {"completed", "complete", "success", "succeeded", "pass", "passed"}:
        return "complete"
    if word in {"error", "errors", "failed", "failure", "failures"}:
        return "error"
    if word in {"cancelled", "canceled", "cancel", "cancelacknowledged",
                "cancel_acknowledged"}:
        return "cancelled"
    if word in {"running", "inprogress"}:
        return "running"
    if word in {"queued", "queue", "pending", "submitted", "saving", "starting"}:
        return "queued"
    return "unknown"


def parse_status_output(stdout: str, returncode: int = 0) -> Tuple[str, str]:
    """Return (state, detail).

    ``returncode`` is the exit code of the `kaggle kernels status` command
    itself (the CLI returns non-zero when the latest run is in error).
    """
    text = stdout or ""
    detail = ""
    state = "unknown"

    match = _STATUS_RE.search(text)
    if match:
        state = normalize_status_token(match.group(1))
    else:
        lowered = text.lower()
        for keyword, mapped in _KEYWORDS:
            if keyword in lowered:
                state = mapped
                break

    failure = _FAILURE_RE.search(text)
    if failure:
        detail = failure.group(1).strip()

    # The CLI exits non-zero for an errored run even before we parse text.
    if returncode not in (0, None) and state in {"unknown", "complete"}:
        state = "error"
        detail = detail or f"kaggle CLI exit code {returncode}"

    if state == "unknown" and not detail:
        detail = f"unrecognized status output (cli exit {returncode})"
    return state, detail


def failure_notices() -> None:
    """Surface the cause of a terminal kernel failure as annotations.

    The Actions job log needs sign-in, and the deployed polling loop only
    prints the kernel log there. When the status parser (run on every poll)
    sees a terminal failure it reports the failed version's status, log tail,
    failure.txt and compact report itself, so one run explains its own
    failure. Best effort with the same CLI and credential the job already
    uses; nothing here can change the printed state or the exit code.
    """
    import os

    kernel = os.environ.get("TARGET_KERNEL")
    if not kernel or not os.environ.get("KAGGLE_API_TOKEN"):
        return  # not on the control-plane runner (e.g. unit tests)
    try:
        try:
            from .summarize_kernel_backup import replaced_run_notices
        except ImportError:  # executed as a script: sibling module on sys.path[0]
            from summarize_kernel_backup import replaced_run_notices
    except Exception:
        return
    try:
        replaced_run_notices(kernel, prefix="Kernel failure")
    except Exception:
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli-output", default=None,
        help="Captured stdout of `kaggle kernels status`; reads stdin if omitted",
    )
    parser.add_argument("--cli-exit", type=int, default=0,
                        help="Exit code of the status command")
    args = parser.parse_args(argv)

    raw = args.cli_output if args.cli_output is not None else sys.stdin.read()
    state, detail = parse_status_output(raw, args.cli_exit)
    print(state)
    if detail:
        print(f"detail: {detail}", file=sys.stderr)
    if state in TERMINAL_FAILURE:
        failure_notices()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
