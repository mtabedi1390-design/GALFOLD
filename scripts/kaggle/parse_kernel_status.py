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


def _sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _run_quiet(cmd, timeout):
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as exc:  # diagnostics never fail the workflow step
        class _R:
            returncode, stdout, stderr = 1, "", f"{type(exc).__name__}: {exc}"
        return _R()


def _publish_dataset(folder, slug, title, message):
    """Create (or version) a PRIVATE dataset from ``folder``; private is the CLI default."""
    import json as _json
    from pathlib import Path as _P
    (folder / "dataset-metadata.json").write_text(_json.dumps({
        "title": title, "id": slug, "licenses": [{"name": "CC0-1.0"}]}), encoding="utf-8")
    r = _run_quiet(["kaggle", "datasets", "create", "-p", str(folder), "-q"], 3600)
    if r.returncode != 0:  # exists already: add a version
        r = _run_quiet(["kaggle", "datasets", "version", "-p", str(folder), "-m", message, "-q", "-r", "skip"], 3600)
    return r.returncode == 0, " ".join((r.stdout + r.stderr).split())[-600:]


def publish_session_outputs() -> None:
    """After a COMPLETED kernel: persist what the kernel itself cannot keep.

    An acquisition session leaves its new galaxies in the saved kernel output and a
    training session that stopped on its wall-clock budget leaves its recovery
    checkpoint there. Both are published as PRIVATE datasets of the kernel owner
    through the same official CLI and credential this job already uses, so a later
    session can attach them (dataset_sources) and resume. Every galaxy file is
    verified against the SHA-256 recorded in part.json before anything is uploaded.
    Best effort: failures become annotations, never step failures.
    """
    import json as _json
    import os
    import shutil
    import tempfile
    from pathlib import Path as _P
    kernel = os.environ.get("TARGET_KERNEL")
    if not kernel or not os.environ.get("KAGGLE_API_TOKEN"):
        return
    owner = kernel.split("/")[0]
    with tempfile.TemporaryDirectory(prefix="kaggle-outputs-") as tmp:
        tmp = _P(tmp)
        r = _run_quiet(["kaggle", "kernels", "output", kernel, "--path", str(tmp), "--force", "--file-pattern",
                        r"(runtime_report\.json|part\.json|.*\.hdf5|geolift_checkpoint_last\.pt|geolift_events\.jsonl)"], 3600)
        if r.returncode != 0:
            print(f"::notice title=Session outputs::kernel output download failed: {' '.join((r.stdout + r.stderr).split())[-500:]}",
                  file=sys.stderr, flush=True)
            return
        report_path = tmp / "runtime_report.json"
        report = _json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        part_path = tmp / "part.json"
        if part_path.is_file():
            part = _json.loads(part_path.read_text(encoding="utf-8"))
            galaxies = part.get("galaxies") or {}
            bad = []
            for sid, rec in galaxies.items():
                f = tmp / f"{sid}.hdf5"
                if not f.is_file() or not rec.get("sha256") or _sha256_file(f) != rec["sha256"]:
                    bad.append(sid)
            if bad:
                print(f"::notice title=Cohort part rejected::{len(bad)} of {len(galaxies)} galaxy files missing or "
                      f"SHA-256 mismatch ({bad[:5]}); nothing published", file=sys.stderr, flush=True)
            else:
                index = int(((report.get("acquisition_session") or {}).get("part_index")) or 1)
                slug = f"{owner}/galfold-tng50-cohort-p{index:02d}"
                up = tmp / "upload"
                up.mkdir()
                for sid in galaxies:
                    shutil.move(str(tmp / f"{sid}.hdf5"), str(up / f"{sid}.hdf5"))
                shutil.copy(str(part_path), str(up / "part.json"))
                complete = bool((part.get("session") or {}).get("cohort_complete"))
                ok, tail = _publish_dataset(up, slug, f"GALFOLD TNG50 cohort part {index:02d}",
                                            f"cohort part {index:02d}: {len(galaxies)} galaxies")
                print(f"::notice title={'Cohort part published' if ok else 'Cohort part publish failed'}::"
                      f"{slug}: {len(galaxies)} galaxies, cohort_complete={complete}, attached_parts="
                      f"{(report.get('acquisition_session') or {}).get('parts_attached')} {tail}",
                      file=sys.stderr, flush=True)
        ck = tmp / "geolift_checkpoint_last.pt"
        train = report.get("geolift_train") or {}
        cfg_path = os.environ.get("TRAIN_CONFIG")
        wants_resume = False
        if cfg_path and _P(cfg_path).is_file():
            try:
                wants_resume = bool(_json.loads(_P(cfg_path).read_text(encoding="utf-8")).get("publish_resume_dataset"))
            except Exception:
                wants_resume = False
        if ck.is_file() and train.get("stopped") == "time_budget" and wants_resume:
            up = tmp / "resume"
            up.mkdir()
            shutil.copy(str(ck), str(up / "geolift_checkpoint_last.pt"))
            if (tmp / "geolift_events.jsonl").is_file():
                shutil.copy(str(tmp / "geolift_events.jsonl"), str(up / "geolift_events.jsonl"))
            ok, tail = _publish_dataset(up, f"{owner}/galfold-geolift-hvae-pr-v2-resume",
                                        "GALFOLD GeoLift HVAE PR v2 resume",
                                        f"resume checkpoint step {train.get('steps')}")
            print(f"::notice title={'Resume checkpoint published' if ok else 'Resume checkpoint publish failed'}::"
                  f"step={train.get('steps')} epochs_done={train.get('epochs_done')} "
                  f"sha256={_sha256_file(ck)[:16]} {tail}", file=sys.stderr, flush=True)
        elif ck.is_file():
            print(f"::notice title=Resume checkpoint::not published (stopped={train.get('stopped')!r}, "
                  f"publish_resume_dataset={wants_resume})", file=sys.stderr, flush=True)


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
    elif state in TERMINAL_SUCCESS:
        try:
            publish_session_outputs()
        except Exception as exc:  # diagnostics never change the printed state
            print(f"::notice title=Session outputs::publishing failed: {type(exc).__name__}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
