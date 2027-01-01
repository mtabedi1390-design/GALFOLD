"""Kaggle kernel lifecycle for the dedicated GeoLift kernel: upload without running.

The notebook secret that authorises TNG access (``TNG_API_KEY``) was not served to
runs triggered through the push API (HTTP 400, ``KernelWorkerStatus.ERROR`` before
any acquisition). The control plane therefore never executes the kernel. It has
explicit operations:

    prepare            build the payload for one exact commit and record the hash
                       of every payload file (``payload_manifest.json``)
    submit             ``kaggle kernels push --no-run`` (Quick Save): a new kernel
                       version is saved and no cell is executed; the version
                       number and the time of the upload are recorded
                       (``submission.json``)
    status             the latest kernel state and whether a run newer than the
                       submission exists (stale-run detection); can wait for one
    collect            download and verify the outputs of a run started after the
                       submission (logs, manifests, checkpoints, acquisition
                       artefacts) or explain why that run failed
    fetch-submission   download the newest submission record artifact of this
                       repository (for status/collect runs started by hand)
    push-plan          the operation a push asks for (GitHub only dispatches a
                       workflow whose file is on the default branch, so an
                       operation can also be requested by pushing a command
                       file ``infra/tng/lifecycle/<operation>.json``)

A person executes the uploaded version from the authenticated Kaggle editor
(**Save Version -> Save & Run All**). Every collected run must have started after
the submission and must have checked out the submitted commit; the outputs of any
earlier run are reported as stale and are never accepted. Nothing here reads,
prints or stores the TNG key: the kernel reads it from the notebook secret at run
time and records only whether it was present.

Exit codes of ``collect``: 0 verified run; 1 the run failed; 2 the run completed
but its evidence was rejected; 3 no execution since the submission (not run yet,
or stale outputs of an earlier run); 4 the control plane itself failed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
KERNEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]*$")
# "Kernel version 12 successfully saved without running.  See https://www.kaggle.com/..."
PUSH_RE = re.compile(r"Kernel version (\d+) successfully (saved without running|pushed)", re.IGNORECASE)
RUN_CONFIG_RE = re.compile(r"RUN_CONFIG: dict\[str, Any\] = json\.loads\((.+)\)\n")
SUBMISSION_ARTIFACT = "galfold-kernel-submission"
CLOCK_SKEW_S = 120  # a manual run starts after the upload; tolerate clock drift
LIGHT_NAMES = (r"runtime_report\.json|run_manifest\.json|failure\.txt|direct_tng_manifest\.json|"
               r"direct_tng_validation\.json|direct_tng_dataset_info\.json|geolift_summary\.json|"
               r"geolift_eval_test\.json|geolift_loss_curves\.csv|geolift_dataset_info\.json|"
               r"geolift_events\.jsonl|geolift_events_tail\.jsonl|part\.json|[^/]*\.log")
HEAVY_NAMES = r".*\.hdf5|geolift_checkpoint_.*\.pt"
# a push under these paths starts the lifecycle: a request is uploaded, a command
# file names the operation that follows (or replaces) the upload
REQUEST_PREFIX = "infra/tng/requests/"
COMMAND_PREFIX = "infra/tng/lifecycle/"
COMMAND_OPERATIONS = ("submit", "status", "collect", "inspect")
COMMAND_KEYS = {"request_file", "wait", "heavy", "min_epochs", "expected_commit", "submitted_after",
                "resume_dataset_id"}  # plus the free-form seq, note and purpose


def file_pattern(heavy: bool = False) -> str:
    """`--file-pattern` of `kaggle kernels output`: diagnostics only, or with checkpoints and catalogs."""
    return "(" + LIGHT_NAMES + ("|" + HEAVY_NAMES if heavy else "") + ")$"


PAYLOAD_FILES = {"galfold_remote_runner.py", "kernel-metadata.json"}


# ---- helpers ---------------------------------------------------------------------------
def _notice(title: str, body: str, limit: int = 3800) -> None:
    """GitHub Actions annotation on stderr; stdout stays machine-readable."""
    print(f"::notice title={title}::{' '.join(str(body).split())[:limit]}", file=sys.stderr, flush=True)


def _error(body: str, limit: int = 3800) -> None:
    print(f"::error::{' '.join(str(body).split())[:limit]}", file=sys.stderr, flush=True)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run one control-plane command; never raises (the caller inspects the result)."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as exc:  # executable missing, timeout, ...
        return subprocess.CompletedProcess(cmd, 1, "", f"{type(exc).__name__}: {exc}")


def _tail(text: str, limit: int = 600) -> str:
    return " ".join(str(text).split())[-limit:]


def _sibling(name: str):
    """Import a module that lives next to this file (as a package in tests, as a script in CI)."""
    try:
        return __import__(f"scripts.kaggle.{name}", fromlist=[name])
    except ImportError:
        return __import__(name)


# ---- payload ---------------------------------------------------------------------------
def rendered_run_config(payload_dir: Path) -> dict[str, Any] | None:
    """The ``RUN_CONFIG`` pinned inside the rendered runner (commit, mode, controls)."""
    match = RUN_CONFIG_RE.search((payload_dir / "galfold_remote_runner.py").read_text(encoding="utf-8"))
    if not match:
        return None
    try:
        return json.loads(ast.literal_eval(match.group(1)))
    except Exception:
        return None


def payload_hashes(payload_dir: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(payload_dir.iterdir()) if p.is_file()}


def verify_payload(payload_dir: Path, manifest_path: Path, commit: str, kernel: str) -> dict[str, Any]:
    """The payload is exactly the one built for ``commit``: same files, same bytes."""
    problems: list[str] = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("commit") != commit:
        problems.append(f"payload manifest commit {manifest.get('commit')} != {commit}")
    have = payload_hashes(payload_dir)
    if have != (manifest.get("payload_sha256") or {}):
        problems.append(f"payload files differ from the manifest: {sorted(have)} vs {sorted(manifest.get('payload_sha256') or {})}")
    if set(have) != PAYLOAD_FILES:
        problems.append(f"unexpected payload files: {sorted(have)}")
    run_config = rendered_run_config(payload_dir) or {}
    if run_config.get("commit") != commit:
        problems.append(f"rendered runner pins commit {run_config.get('commit')!r}, expected {commit}")
    meta = json.loads((payload_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    if meta.get("id") != kernel:
        problems.append(f"kernel-metadata id {meta.get('id')!r} != {kernel}")
    if str(meta.get("is_private")).lower() != "true":
        problems.append("kernel-metadata.json does not declare a private kernel")
    return {"passed": not problems, "problems": problems, "files": have, "mode": run_config.get("mode")}


def cmd_prepare(argv=None) -> int:
    import contextlib

    build_payload_main = _sibling("build_payload").main
    ap = argparse.ArgumentParser(description="Build the kernel payload for one exact commit.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--template", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--record", required=True, type=Path, help="where payload_manifest.json is written (outside the payload)")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--dataset-source", action="append", default=[])
    args = ap.parse_args(argv)
    kernel = os.environ.get("KAGGLE_KERNEL_ID", "").strip()
    if not KERNEL_RE.fullmatch(kernel) or not COMMIT_RE.fullmatch(args.commit):
        _error("KAGGLE_KERNEL_ID (username/kernel-slug) and a full 40-character commit are required")
        return 4
    extra = [item for source in args.dataset_source for item in ("--dataset-source", source)]
    build = ["--config", str(args.config), "--template", str(args.template), "--output", str(args.output),
             "--commit", args.commit, *extra]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries this tool's own JSON only
        built = build_payload_main(build)
    if built != 0:
        return 4
    _write_json(args.record, {"format": 1, "kernel": kernel, "commit": args.commit, "config": str(args.config),
                              "config_sha256": sha256_file(args.config), "prepared_utc": utc_now(),
                              "payload_sha256": payload_hashes(args.output)})
    check = verify_payload(args.output, args.record, args.commit, kernel)
    if not check["passed"]:
        _error("Payload verification failed: " + "; ".join(check["problems"]))
        return 4
    print(json.dumps({"payload": str(args.output), "kernel": kernel, "commit": args.commit,
                      "mode": check["mode"], "files": check["files"]}, indent=1))
    return 0


# ---- submission ------------------------------------------------------------------------
def push_no_run(payload_dir: Path, kernel: str, accelerator: str, timeout: int) -> dict[str, Any]:
    """Upload a new kernel version WITHOUT executing it (``--no-run`` is the CLI's Quick Save)."""
    cmd = ["kaggle", "kernels", "push", "--path", str(payload_dir), "--accelerator", accelerator,
           "--timeout", str(int(timeout)), "--no-run"]
    proc = _run(cmd, 3600)
    text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    match = PUSH_RE.search(text)
    url = re.search(r"https?://\S+", text)
    result: dict[str, Any] = {"returncode": proc.returncode, "version": int(match.group(1)) if match else None,
                              "outcome": match.group(2).lower() if match else None,
                              "url": url.group(0) if url else None, "output": _tail(text)}
    if proc.returncode != 0:
        result["problem"] = f"kaggle push failed (exit {proc.returncode})"
    elif match is None:
        result["problem"] = "kaggle push did not report a saved version"
    elif result["outcome"] != "saved without running":
        result["problem"] = "kaggle reported a run although --no-run was given (the kernel may have been executed)"
    return result


def cmd_submit(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Upload the payload as a new kernel version without running it.")
    ap.add_argument("--payload", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path, help="payload_manifest.json written by prepare")
    ap.add_argument("--record", required=True, type=Path, help="submission.json to write")
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    ap.add_argument("--timeout", type=int, default=10800)
    ap.add_argument("--request-file", default=None, help="the request uploaded (kept in the record)")
    ap.add_argument("--cohort-size", type=int, default=None, help="galaxies the request asks for (kept in the record)")
    ap.add_argument("--min-epochs", type=int, default=None, help="evidence floor of the request (kept in the record)")
    args = ap.parse_args(argv)
    if not KERNEL_RE.fullmatch(args.kernel):
        _error("--kernel must be username/kernel-slug")
        return 4
    if args.cohort_size is not None and args.cohort_size < 1:
        _error("--cohort-size must be >= 1")
        return 4
    if args.min_epochs is not None and args.min_epochs < 1:
        _error("--min-epochs must be >= 1")
        return 4
    commit = json.loads(args.manifest.read_text(encoding="utf-8")).get("commit")
    check = verify_payload(args.payload, args.manifest, commit, args.kernel)
    if not check["passed"]:
        _error("Refusing to upload: " + "; ".join(check["problems"]))
        return 4
    submitted = utc_now()
    result = push_no_run(args.payload, args.kernel, args.accelerator, args.timeout)
    record = {"format": 1, "kernel": args.kernel, "commit": commit, "mode": check["mode"],
              "accelerator": args.accelerator, "timeout_seconds": int(args.timeout),
              "payload_sha256": check["files"], "submitted_utc": submitted,
              "submitted_version": result["version"], "url": result["url"],
              "push_returncode": result["returncode"], "push_output": result["output"]}
    # what a later status/collect run verifies against: the request that was uploaded
    for key, value in (("request_file", args.request_file), ("cohort_size", args.cohort_size),
                       ("min_epochs", args.min_epochs)):
        if value is not None:
            record[key] = value
    _write_json(args.record, record)
    if "problem" in result:
        _error(f"{result['problem']}: {result['output']}")
        return 4
    _notice("Kernel version saved without running",
            f"version={result['version']} commit={commit} kernel={args.kernel} url={result['url']}")
    print(json.dumps(record, indent=1))
    return 0


# ---- status and collection -------------------------------------------------------------
def kernel_output(kernel: str, out_dir: Path, pattern: str) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cmd = ["kaggle", "kernels", "output", kernel, "--path", str(out_dir), "--file-pattern", pattern, "--force", "--quiet"]
    proc = _run(cmd, 5400)
    return {"returncode": proc.returncode, "output": _tail(f"{proc.stdout or ''} {proc.stderr or ''}"),
            "files": sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())}


def kernel_logs(kernel: str, out_path: Path) -> dict[str, Any]:
    proc = _run(["kaggle", "kernels", "logs", kernel], 600)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(f"{proc.stdout or ''}{proc.stderr or ''}", encoding="utf-8")
    return {"returncode": proc.returncode, "bytes": out_path.stat().st_size}


def run_freshness(report: dict[str, Any], expected_commit: str | None, submitted_utc: str | None) -> dict[str, Any]:
    """Is this report from a run of the submitted commit that started after the submission?"""
    reasons: list[str] = []
    started = report.get("timestamp_utc") or (report.get("run_metadata") or {}).get("started_utc")
    requested, checked = report.get("requested_commit"), report.get("checked_out_commit")
    if expected_commit is not None and (requested != expected_commit or checked != expected_commit):
        reasons.append(f"run checked out {checked!r}; the submission pinned {expected_commit}")
    started_after = None
    if submitted_utc is None:
        reasons.append("no submission time is known: cannot tell whether the run follows the submission")
    elif not started:
        reasons.append("the run report has no start time")
    else:
        try:
            started_after = parse_utc(str(started)) >= parse_utc(submitted_utc) - timedelta(seconds=CLOCK_SKEW_S)
        except Exception as exc:
            reasons.append(f"unparseable run start time {started!r}: {type(exc).__name__}")
        else:
            if not started_after:
                reasons.append(f"the run started at {started}, before the submission at {submitted_utc}: stale outputs of an earlier run")
    return {"fresh": not reasons, "reasons": reasons, "run_started_utc": started,
            "requested_commit": requested, "checked_out_commit": checked,
            "started_after_submission": started_after}


def load_pin(record_path: Path | None, expected_commit: str | None, submitted_after: str | None) -> dict[str, Any]:
    """What a run must match: the recorded submission, explicit arguments, or nothing."""
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path and record_path.is_file() else {}
    return {"commit": expected_commit or record.get("commit"),
            "submitted_utc": submitted_after or record.get("submitted_utc"),
            "submitted_version": record.get("submitted_version"), "record": record}


def inspect_run(kernel: str, pin: dict[str, Any], scratch: Path) -> dict[str, Any]:
    """Latest kernel state, its light outputs and the freshness verdict (no heavy download)."""
    proc = _run(["kaggle", "kernels", "status", kernel], 300)
    state, _detail = _sibling("parse_kernel_status").parse_status_output(proc.stdout or "", proc.returncode)
    light = scratch / "light"
    download = kernel_output(kernel, light, file_pattern())
    info: dict[str, Any] = {"state": state, "status_raw": _tail(f"{proc.stdout or ''} {proc.stderr or ''}", 300),
                            "download_returncode": download["returncode"], "report": None, "manifest": None,
                            "failure": None}
    for key, name in (("report", "runtime_report.json"), ("manifest", "run_manifest.json")):
        path = light / name
        if path.is_file():
            try:
                info[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                info[f"{key}_error"] = type(exc).__name__
    if (light / "failure.txt").is_file():
        info["failure"] = (light / "failure.txt").read_text(encoding="utf-8", errors="replace")[:4000]
    if info["report"] is None:
        info["freshness"] = {"fresh": False, "run_started_utc": None,
                             "reasons": ["no runtime report in the kernel output: no execution since the upload"]}
    else:
        info["freshness"] = run_freshness(info["report"], pin["commit"], pin["submitted_utc"])
    if info["manifest"] is not None and pin["commit"] and info["manifest"].get("commit") != pin["commit"]:
        info["freshness"]["fresh"] = False
        info["freshness"]["reasons"].append(f"run_manifest commit {info['manifest'].get('commit')} != {pin['commit']}")
    info["manual_run_detected"] = bool(info["freshness"]["fresh"])
    info["light_files"] = {name: (light / name).read_bytes() for name in
                           ("runtime_report.json", "run_manifest.json", "failure.txt") if (light / name).is_file()}
    return info


def wait_for_manual_run(kernel: str, pin: dict[str, Any], wait: bool, poll_max: int, interval: float):
    """Poll until a run newer than the submission ends (bounded); one look without ``wait``."""
    with tempfile.TemporaryDirectory(prefix="galfold-status-") as tmp:
        attempts = 0
        while True:
            attempts += 1
            info = inspect_run(kernel, pin, Path(tmp))
            if (info["manual_run_detected"] and info["state"] in {"complete", "error", "cancelled"}) \
                    or not wait or attempts >= max(1, poll_max):
                return info, attempts
            print(f"[poll {attempts}/{poll_max}] state={info['state']} "
                  f"manual_run_detected={info['manual_run_detected']}", flush=True)
            time.sleep(interval)


def cmd_status(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latest kernel state and stale-run detection.")
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--record", type=Path, default=None, help="submission.json of the upload")
    ap.add_argument("--expected-commit", default=None)
    ap.add_argument("--submitted-after", default=None, help="RFC 3339 upload time, when no record is given")
    ap.add_argument("--wait", action="store_true", help="poll until a run newer than the submission has ended")
    ap.add_argument("--poll-max", type=int, default=240)
    ap.add_argument("--interval", type=float, default=45.0)
    args = ap.parse_args(argv)
    pin = load_pin(args.record, args.expected_commit, args.submitted_after)
    info, attempts = wait_for_manual_run(args.kernel, pin, args.wait, args.poll_max, args.interval)
    verdict = {"kernel": args.kernel, "state": info["state"], "manual_run_detected": info["manual_run_detected"],
               "freshness": info["freshness"], "expected_commit": pin["commit"],
               "submitted_version": pin["submitted_version"], "polled": attempts}
    if info["manual_run_detected"]:
        _notice("Manual run detected",
                f"state={info['state']} started={info['freshness'].get('run_started_utc')} commit={pin['commit']}")
    else:
        _notice("No execution since the submission", "; ".join(info["freshness"]["reasons"]))
    print(json.dumps(verdict, indent=1, default=str))
    if not info["manual_run_detected"]:
        return 3
    return 0 if info["state"] == "complete" else 1


def _evidence_problems(report: dict[str, Any], cohort_size: int | None, min_epochs: int) -> list[str]:
    if report.get("acquisition_only"):
        return []  # an acquisition session is judged by its published part, not by training evidence
    if cohort_size is None:
        return ["no cohort size is known for this submission: the real-data evidence gate was not applied"]
    result = _sibling("verify_real_data_evidence").verify(report, int(cohort_size), min_epochs=min_epochs)
    return [] if result["passed"] else result["problems"]


def verify_collected(out_dir: Path, report: dict[str, Any]) -> list[str]:
    """Integrity of the downloaded run: checkpoints match the hashes recorded by the run itself."""
    train = report.get("geolift_train") or {}
    problems = []
    for name, key in (("geolift_checkpoint_best.pt", "checkpoint_sha256"),
                      ("geolift_checkpoint_last.pt", "checkpoint_last_sha256")):
        path = out_dir / name
        if path.is_file() and train.get(key) and sha256_file(path) != train[key]:
            problems.append(f"{name} does not match the SHA-256 recorded in the runtime report")
    if report.get("acquisition_only") and not (out_dir / "part.json").is_file():
        problems.append("acquisition session without part.json in the kernel output")
    return problems


def cmd_collect(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Collect and verify the outputs of a manual run.")
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--expected-commit", default=None)
    ap.add_argument("--submitted-after", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--wait", action="store_true", help="poll until a run newer than the submission has ended")
    ap.add_argument("--poll-max", type=int, default=240)
    ap.add_argument("--interval", type=float, default=45.0)
    ap.add_argument("--heavy", action="store_true",
                    help="also download checkpoints and galaxy catalogs (large; keep them out of public artifacts)")
    ap.add_argument("--cohort-size", type=int, default=None,
                    help="galaxies the evidence gate expects (default: cohort_size of the submission record)")
    ap.add_argument("--min-epochs", type=int, default=None,
                    help="minimum full optimiser epochs (default: min_epochs of the submission record, else 1)")
    args = ap.parse_args(argv)
    pin = load_pin(args.record, args.expected_commit, args.submitted_after)
    # the submission's own context is the default; explicit arguments are the only override
    cohort_size = args.cohort_size if args.cohort_size is not None else pin["record"].get("cohort_size")
    min_epochs = args.min_epochs if args.min_epochs is not None else (pin["record"].get("min_epochs") or 1)
    info, attempts = wait_for_manual_run(args.kernel, pin, args.wait, args.poll_max, args.interval)
    state, report = info["state"], info["report"] or {}
    base = {"kernel": args.kernel, "state": state, "started": info["freshness"].get("run_started_utc"),
            "expected_commit": pin["commit"], "polled": attempts, "cohort_size": cohort_size,
            "min_epochs": min_epochs}
    if not info["manual_run_detected"]:
        kernel_logs(args.kernel, args.out / "previous_run.log")
        verdict = {**base, "verdict": "not_run", "freshness": info["freshness"]}
        _write_json(args.out / "collection.json", verdict)
        _error("No execution since the submission: " + "; ".join(info["freshness"]["reasons"]))
        print(json.dumps(verdict, indent=1, default=str))
        return 3
    if state != "complete" or info["failure"] is not None or report.get("status") != "passed":
        logs = kernel_logs(args.kernel, args.out / "kernel_logs.txt")
        for name, blob in info["light_files"].items():  # the failed run's own diagnostics
            (args.out / name).write_bytes(blob)
        verdict = {**base, "verdict": "failed", "logs": logs,
                   "failure": (info["failure"] or "")[:1500] or (report.get("failure") or "")[:1500],
                   "notebook_secret": report.get("kaggle_notebook_secret_TNG_API_KEY")}
        _write_json(args.out / "collection.json", verdict)
        _error(f"The manual run ended in state {state}: {verdict['failure'] or 'see kernel_logs.txt'}")
        print(json.dumps(verdict, indent=1, default=str))
        return 1
    download = kernel_output(args.kernel, args.out, file_pattern(args.heavy))
    problems = []
    if not (args.out / "runtime_report.json").is_file() or not (args.out / "run_manifest.json").is_file():
        problems.append("runtime_report.json or run_manifest.json missing from the kernel output")
    else:
        report = json.loads((args.out / "runtime_report.json").read_text(encoding="utf-8"))
        verifier = _sibling("verify_runtime_report")
        problems += verifier.verify(args.out / "runtime_report.json", args.out / "run_manifest.json", None,
                                    expected_commit=pin["commit"], require_gpu=True, require_compile=False)["reasons"]
        problems += verify_collected(args.out, report)
        problems += _evidence_problems(report, cohort_size, min_epochs)
        if report.get("acquisition_only"):
            os.environ.setdefault("TARGET_KERNEL", args.kernel)
            problems += _publish_session_outputs()
        if not problems:
            try:
                verifier.evidence_annotations(report)
            except Exception as exc:  # annotations are informational only
                _notice("Evidence annotations unavailable", type(exc).__name__)
    verdict = {**base, "verdict": "verified" if not problems else "rejected", "files": download["files"],
               "heavy": bool(args.heavy), "problems": problems}
    _write_json(args.out / "collection.json", verdict)
    print(json.dumps(verdict, indent=1, default=str))
    if problems:
        _error("Evidence rejected: " + "; ".join(problems))
        return 2
    _notice("Manual run verified", f"commit={pin['commit']} started={verdict['started']} files={len(download['files'])}")
    return 0


def _publish_session_outputs() -> list[str]:
    """An acquisition session's part (or a time-budget stop's checkpoint) is persisted as a
    private Kaggle dataset by the same best-effort ferry the polling workflow used; its
    outcome is reported as annotations."""
    try:
        _sibling("parse_kernel_status").publish_session_outputs()
    except Exception as exc:
        return [f"session output publication failed: {type(exc).__name__}"]
    return []


# ---- submission record across workflow runs -------------------------------------------
def latest_submission(out_dir: Path, repository: str) -> dict[str, Any]:
    """Download the newest ``galfold-kernel-submission`` artifact with the GitHub CLI."""
    query = f"repos/{repository}/actions/artifacts?name={SUBMISSION_ARTIFACT}&per_page=20"
    listing = _run(["gh", "api", query, "--jq",
                    "[.artifacts[] | {id, run_id: .workflow_run.id, expired, head_sha: .workflow_run.head_sha}]"], 120)
    try:
        artifacts = [a for a in json.loads(listing.stdout or "[]") if isinstance(a, dict) and not a.get("expired")]
    except json.JSONDecodeError:
        artifacts = []
    if not artifacts:
        return {"found": False, "problem": _tail(listing.stdout or listing.stderr, 300)}
    newest = artifacts[0]
    target = out_dir / str(newest["id"])
    target.mkdir(parents=True, exist_ok=True)
    download = _run(["gh", "run", "download", str(newest["run_id"]), "-n", SUBMISSION_ARTIFACT, "-D", str(target)], 300)
    if download.returncode != 0:
        return {"found": False, "problem": _tail(download.stdout or download.stderr, 300)}
    hits = sorted(target.rglob("submission.json"))
    if not hits:
        return {"found": False, "problem": "the artifact holds no submission.json"}
    return {"found": True, "path": hits[0], "artifact": newest}


def cmd_fetch_submission(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch the newest submission record artifact of the repository.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    args = ap.parse_args(argv)
    if not args.repository:
        _error("--repository (or GITHUB_REPOSITORY) is required")
        return 4
    found = latest_submission(args.out, args.repository)
    print(json.dumps(found, indent=1, default=str))
    if not found["found"]:
        _error(f"No submission record found: {found.get('problem')}")
        return 4
    return 0


# ---- operations requested by a push ----------------------------------------------------
def command_options(data: Any, root: Path = Path(".")) -> tuple[dict[str, Any], list[str]]:
    """The options of a command file are the workflow_dispatch inputs of the same names."""
    if not isinstance(data, dict):
        return {}, ["the command file must hold a JSON object"]
    problems: list[str] = []
    unknown = sorted(set(data) - COMMAND_KEYS - {"seq", "note", "purpose"})
    if unknown:
        problems.append(f"unknown command keys {unknown}; allowed: {sorted(COMMAND_KEYS | {'seq', 'note', 'purpose'})}")
    for key in ("wait", "heavy"):
        if key in data and not isinstance(data[key], bool):
            problems.append(f"{key} must be true or false")
    if "min_epochs" in data and not (isinstance(data["min_epochs"], int) and not isinstance(data["min_epochs"], bool)
                                     and data["min_epochs"] >= 1):
        problems.append("min_epochs must be an integer >= 1")
    if "expected_commit" in data and not COMMIT_RE.fullmatch(str(data["expected_commit"])):
        problems.append("expected_commit must be a full 40-hex commit SHA")
    if "submitted_after" in data:
        try:
            parse_utc(str(data["submitted_after"]))
        except Exception:
            problems.append("submitted_after must be an RFC 3339 time such as 2027-01-02T10:00:00Z")
    if "resume_dataset_id" in data and not KERNEL_RE.fullmatch(str(data["resume_dataset_id"])):
        problems.append("resume_dataset_id must be an owner/slug Kaggle dataset handle")
    if "request_file" in data:
        path = str(data["request_file"])
        if not path.startswith(REQUEST_PREFIX) or ".." in Path(path).parts:
            problems.append(f"request_file must be a file under {REQUEST_PREFIX}")
        elif not (root / path).is_file():
            problems.append(f"request_file not found: {path}")
    return {key: data[key] for key in COMMAND_KEYS if key in data}, problems


def push_plan(event: dict[str, Any], root: Path = Path(".")) -> dict[str, Any]:
    """What a push asks for, from the files it added or modified.

    A file under ``infra/tng/requests/`` is uploaded. A command file
    ``infra/tng/lifecycle/<operation>.json`` (the workflow_dispatch inputs of that
    operation as a JSON object) runs that operation; ``submit.json`` uploads the
    request it names, any other command may follow an uploaded request in the same
    push. Deletions and non-JSON files request nothing. Anything ambiguous is a
    problem: the workflow fails instead of guessing.
    """
    changed = sorted({str(name) for commit in event.get("commits") or [] if isinstance(commit, dict)
                      for kind in ("added", "modified") for name in (commit.get(kind) or [])})
    requests = [p for p in changed if p.startswith(REQUEST_PREFIX)]
    commands = [p for p in changed if p.startswith(COMMAND_PREFIX) and p.endswith(".json")]
    problems: list[str] = []
    for path in commands:
        name = path[len(COMMAND_PREFIX):]
        if "/" in name or name[:-5] not in COMMAND_OPERATIONS:
            problems.append(f"{path} is not a lifecycle command; expected {COMMAND_PREFIX}<operation>.json "
                            f"with <operation> one of {', '.join(COMMAND_OPERATIONS)}")
    named = [p for p in commands if "/" not in p[len(COMMAND_PREFIX):] and p[len(COMMAND_PREFIX):-5] in COMMAND_OPERATIONS]
    if len(named) > 1:
        problems.append("one command per push, found: " + ", ".join(named))
    operation, command_file, options = "none", None, {}
    if len(named) == 1:
        command_file = named[0]
        operation = command_file[len(COMMAND_PREFIX):-5]
        try:
            data = json.loads((root / command_file).read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append(f"cannot read {command_file}: {type(exc).__name__}")
        else:
            options, option_problems = command_options(data, root)
            problems += option_problems
    upload = bool(requests) or operation == "submit"
    if operation == "none" and requests:
        operation = "submit"  # a pushed request is the submit operation
    if command_file and operation == "submit" and requests:
        problems.append("push either a request file or submit.json, not both: " + ", ".join(requests))
    request_file = options.get("request_file") or (requests[0] if len(requests) == 1 else None)
    return {"operation": operation, "upload": upload, "command_file": command_file,
            "request_file": request_file, "options": options, "problems": problems,
            "changed": changed,
            "ignored": [p for p in changed if p.startswith(COMMAND_PREFIX) and not p.endswith(".json")]}


def cmd_push_plan(argv=None) -> int:
    """Print the plan of a push event as GITHUB_ENV lines (OPERATION, UPLOAD, ...)."""
    ap = argparse.ArgumentParser(description="Resolve the lifecycle operation a push asks for.")
    ap.add_argument("--event", required=True, type=Path, help="the push event payload (GITHUB_EVENT_PATH)")
    args = ap.parse_args(argv)
    try:
        event = json.loads(args.event.read_text(encoding="utf-8"))
    except Exception as exc:
        _error(f"cannot read the push event {args.event}: {type(exc).__name__}")
        return 4
    plan = push_plan(event)
    print(json.dumps(plan, indent=1, default=str), file=sys.stderr, flush=True)
    if plan["problems"]:
        _error("; ".join(plan["problems"]))
        return 4
    options = plan["options"]
    values = {"OPERATION": plan["operation"], "UPLOAD": "true" if plan["upload"] else "false",
              "COMMAND_FILE": plan["command_file"] or "", "REQUEST_FILE": plan["request_file"] or "",
              "WAIT_FLAG": "--wait" if options.get("wait") else "",
              "COLLECT_HEAVY": "--heavy" if options.get("heavy") else "",
              "MIN_EPOCHS_INPUT": "" if options.get("min_epochs") is None else str(options["min_epochs"]),
              "EXPECTED_COMMIT": options.get("expected_commit") or "",
              "SUBMITTED_AFTER": options.get("submitted_after") or "",
              "RESUME_DATASET_INPUT": options.get("resume_dataset_id") or ""}
    for key, value in values.items():
        print(f"{key}={value}", flush=True)
    return 0


OPERATIONS = {"prepare": cmd_prepare, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect,
              "fetch-submission": cmd_fetch_submission, "push-plan": cmd_push_plan}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in OPERATIONS:
        print(f"usage: kernel_lifecycle.py {{{'|'.join(OPERATIONS)}}} [...]\n\n{__doc__.splitlines()[0]}", file=sys.stderr)
        return 4
    return OPERATIONS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
