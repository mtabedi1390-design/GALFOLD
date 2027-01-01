"""Verify downloaded Kaggle diagnostics actually prove remote success.

A green GitHub Actions run must mean the remote computation completed and
passed its required checks. This tool is the executable definition of
that claim: it fails closed on any missing or inconsistent evidence.

Checks (all must pass, exit 0):
  1. `runtime_report.json` exists, parses, and reports status == "passed".
  2. `failure.txt` is absent (its presence means the remote runner raised).
  3. `run_manifest.json` exists and its commit matches the report's
     requested commit (when a manifest path is supplied).
  4. The report's requested commit == checked out commit, and both equal
     --expected-commit when provided (exact-SHA source integrity).
  5. repository_checkout == "verified".
  6. When compilation was requested: source_compile == "passed".
  7. When a GPU was required: cuda_available is true, gpu_count >= 1,
     and at least one GPU entry records a name and total memory.
  8. torch_version is recorded.

Exit codes: 0 pass, 1 verification failed, 2 usage error.
Prints a JSON summary (reasons list included) to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load(path: Path, label: str, reasons: List[str]) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        reasons.append(f"missing {label}: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        reasons.append(f"unreadable {label}: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(data, dict):
        reasons.append(f"{label} is not a JSON object")
        return None
    return data


def verify(
    report_path: Path,
    manifest_path: Optional[Path] = None,
    failure_path: Optional[Path] = None,
    expected_commit: Optional[str] = None,
    require_gpu: bool = True,
    require_compile: bool = True,
) -> Dict[str, Any]:
    reasons: List[str] = []
    report = _load(report_path, "runtime report", reasons)

    if failure_path is not None and failure_path.is_file():
        try:
            tail = failure_path.read_text(encoding="utf-8")[:500]
        except OSError:
            tail = "<unreadable>"
        reasons.append(f"failure.txt present: {tail}")

    if report is None:
        return {"passed": False, "reasons": reasons}

    if report.get("status") != "passed":
        reasons.append(
            f"report status is {report.get('status')!r}, expected 'passed'"
        )

    requested = report.get("requested_commit")
    checked_out = report.get("checked_out_commit")
    if not requested or not isinstance(requested, str) or len(requested) != 40:
        reasons.append(f"requested_commit missing or malformed: {requested!r}")
    if not checked_out or not isinstance(checked_out, str) or len(checked_out) != 40:
        reasons.append(f"checked_out_commit missing or malformed: {checked_out!r}")
    if isinstance(requested, str) and isinstance(checked_out, str):
        if requested != checked_out:
            reasons.append(
                f"checkout mismatch: requested {requested}, got {checked_out}"
            )
    if expected_commit is not None:
        if requested != expected_commit:
            reasons.append(
                f"report requested_commit {requested} != expected {expected_commit}"
            )
        if checked_out != expected_commit:
            reasons.append(
                f"report checked_out_commit {checked_out} != expected {expected_commit}"
            )

    if report.get("repository_checkout") != "verified":
        reasons.append(
            f"repository_checkout is {report.get('repository_checkout')!r}"
        )
    if require_compile and report.get("source_compile") != "passed":
        reasons.append(f"source_compile is {report.get('source_compile')!r}")

    if require_gpu:
        if report.get("cuda_available") is not True:
            reasons.append(
                f"cuda_available is {report.get('cuda_available')!r}, expected true"
            )
        gpu_count = report.get("gpu_count")
        if not isinstance(gpu_count, int) or gpu_count < 1:
            reasons.append(f"gpu_count is {gpu_count!r}, expected >= 1")
        gpus = report.get("gpus") or []
        if not gpus:
            reasons.append("gpus list is empty")
        else:
            first = gpus[0]
            if not first.get("name"):
                reasons.append("gpu entry missing name")
            if not isinstance(first.get("total_memory_gib"), (int, float)):
                reasons.append("gpu entry missing total_memory_gib")

    if not report.get("torch_version"):
        reasons.append("torch_version not recorded")

    if manifest_path is not None:
        manifest = _load(manifest_path, "run manifest", reasons)
        if manifest is not None:
            if manifest.get("commit") != requested:
                reasons.append(
                    f"manifest commit {manifest.get('commit')!r} != "
                    f"report requested_commit {requested!r}"
                )

    return {
        "passed": not reasons,
        "reasons": reasons,
        "requested_commit": requested,
        "checked_out_commit": checked_out,
        "cuda_available": report.get("cuda_available"),
        "gpu_count": report.get("gpu_count"),
        "gpus": report.get("gpus"),
        "repository_checkout": report.get("repository_checkout"),
        "source_compile": report.get("source_compile"),
        "torch_version": report.get("torch_version"),
        "torch_cuda_build": report.get("torch_cuda_build"),
        "python": report.get("python"),
        "cpu_count": report.get("cpu_count"),
        "ram_gib": report.get("ram_gib"),
        "status": report.get("status"),
    }


def _notice(title: str, body: str, limit: int = 3800) -> None:
    """Emit a GitHub Actions annotation (stderr: stdout stays machine-readable JSON)."""
    body = " ".join(str(body).split())[:limit]
    print(f"::notice title={title}::{body}", file=sys.stderr, flush=True)


def evidence_annotations(report: Dict[str, Any]) -> None:
    """Surface the facts a reviewer needs as annotations.

    The Actions job log requires sign-in, so a passing verification would
    otherwise be invisible from outside GitHub. Workflow commands are parsed
    from stderr as well, so stdout remains the JSON contract of this tool.
    """
    if not isinstance(report, dict):
        return
    gpus = ", ".join(str(g.get("name")) for g in (report.get("gpus") or []) if isinstance(g, dict))
    _notice("Remote verification",
            f"status={report.get('status')} commit={report.get('checked_out_commit')} "
            f"gpus=[{gpus}] torch={report.get('torch_version')} cuda_build={report.get('torch_cuda_build')} "
            f"ram_gib={report.get('ram_gib')} cpu_count={report.get('cpu_count')}")
    train = report.get("geolift_train")
    if not isinstance(train, dict):
        return
    acq = train.get("direct_tng_acquisition") or {}
    pre = train.get("pretrain_validation") or {}
    cal = train.get("budget_calibration") or {}
    ck = train.get("checkpoint_verification") or {}
    _notice("Real-data acquisition",
            json.dumps({"requested": acq.get("requested"), "acquired": acq.get("acquired"), "failed": acq.get("failed"),
                        "rejected": acq.get("candidates_rejected"), "substitutions": acq.get("substitutions"),
                        "failure_classes": acq.get("failure_classes"), "validation_passed": acq.get("validation_passed"),
                        "genuine_star_filter": acq.get("genuine_star_filter"),
                        "content_class": (acq.get("content_declaration") or {}).get("content_class"),
                        "genuine_stars_total": acq.get("genuine_stars_total"),
                        "wind_phase_excluded_total": acq.get("wind_phase_excluded_total"),
                        "storage_bytes": acq.get("storage_bytes"), "elapsed_s": acq.get("elapsed_s"),
                        "sha256_verified": (pre.get("cohort_manifest_validation") or {}).get("sha256_verified"),
                        "secret_probe": train.get("kaggle_notebook_secret_TNG_API_KEY")}, default=str))
    splits = {k: {"n": (v or {}).get("n"), "overlap": ((v or {}).get("leak") or {}).get("overlap")}
              for k, v in (train.get("splits") or {}).items()}
    _notice("Splits", json.dumps(splits, default=str))
    _notice("Training facts",
            json.dumps({"data_tier": train.get("data_tier"), "steps": train.get("steps"),
                        "grad_finite_steps": train.get("grad_finite_steps"),
                        "grad_nonfinite_skipped": train.get("grad_nonfinite_skipped"),
                        "epochs_requested": train.get("epochs_requested"), "epochs_done": train.get("epochs_done"),
                        "stopped": train.get("stopped"), "params": train.get("params"),
                        "gpu": train.get("gpu"), "gpu_mem_max_mb": train.get("gpu_mem_max_mb"),
                        "wall_s": train.get("wall_s"), "train_wall_s_incl_eval": train.get("training_wall_s_incl_eval"),
                        "steps_per_epoch": cal.get("steps_per_epoch"), "step_wall_s_median": cal.get("step_wall_s_median"),
                        "validation_wall_s": cal.get("validation_wall_s"), "estimated_epoch_s": cal.get("estimated_epoch_s"),
                        "epochs_effective": cal.get("epochs_effective"), "epochs_configured": cal.get("epochs_configured"),
                        "one_cycle_total_steps": cal.get("one_cycle_total_steps"),
                        "samples_per_s_estimate": cal.get("samples_per_s_estimate"),
                        "batch_size_configured": cal.get("batch_size_configured"),
                        "batch_size_effective": cal.get("batch_size_effective"),
                        "batch_fit_attempts": cal.get("batch_fit_attempts"),
                        "gpu_mem_total_mb": cal.get("gpu_mem_total_mb"),
                        "grad_accum": cal.get("grad_accum"), "effective_batch_size": cal.get("effective_batch_size"),
                        "parameter_change": train.get("parameter_change"), "resume_drill": train.get("resume_drill"),
                        "gpu_utilization": train.get("gpu_utilization"),
                        "loader_throughput": pre.get("loader_throughput"), "tests": train.get("tests"),
                        "batches_verified_real": train.get("batches_verified_real"),
                        "loss_curves": train.get("loss_curves")}, default=str))
    _notice("Checkpoints",
            json.dumps({k: {kk: v.get(kk) for kk in ("loads_strictly", "epoch", "step", "has_optimizer",
                                                     "has_scheduler_state", "bytes")}
                        for k, v in ck.items() if isinstance(v, dict)}, default=str))
    _notice("Held-out evaluation", json.dumps(train.get("eval_aggregate"), default=str))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--failure", type=Path, default=None)
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--require-compile", action="store_true")
    args = parser.parse_args(argv)

    result = verify(
        report_path=args.report,
        manifest_path=args.manifest,
        failure_path=args.failure,
        expected_commit=args.expected_commit,
        require_gpu=args.require_gpu,
        require_compile=args.require_compile,
    )
    if result["passed"]:
        try:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            evidence_annotations(report)
        except Exception as exc:  # annotations are informational only
            _notice("Remote verification", f"evidence annotations unavailable: {type(exc).__name__}")
    else:
        _notice("Remote verification", "FAILED: " + "; ".join(result["reasons"]))
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
