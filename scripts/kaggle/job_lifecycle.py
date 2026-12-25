"""CI-side control for on-demand GALFOLD jobs (no orchestration framework).

Subcommands:

  validate     check a job spec against the lifecycle contract
  plan         print the resolved, bounded plan (used by the workflow)
  record       append a finished job's report to the local registry
  report       aggregate status / GPU time / resource usage
  resume-plan  decide which checkpoint a follow-up job should resume from

The registry lives outside Git (``.galfold/jobs/registry.json`` by
default) because it is run history, not source. Nothing here starts,
keeps alive, or polls a GPU session: the workflow pushes a bounded job,
waits for it, and exits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from galfold.job_runtime import (  # noqa: E402
    KAGGLE_SESSION_LIMIT_SECONDS,
    JobSpec,
    JobSpecError,
    format_duration,
    summarize_registry,
)

DEFAULT_REGISTRY = Path(".galfold/jobs/registry.json")


def load_spec(path: Path) -> JobSpec:
    return JobSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_plan(spec: JobSpec, *, kernel_ref: Optional[str] = None) -> Dict[str, Any]:
    """Resolved execution plan. Every number here is a bound, not a guess."""
    return {
        "job_id": spec.job_id,
        "mode": spec.mode,
        "accelerator": spec.accelerator,
        "kernel_ref": kernel_ref,
        "max_wall_seconds": spec.max_wall_seconds,
        "finalize_reserve_seconds": spec.finalize_reserve_seconds,
        "hard_cap_seconds": spec.max_wall_seconds + spec.finalize_reserve_seconds,
        "kaggle_session_limit_seconds": KAGGLE_SESSION_LIMIT_SECONDS,
        "max_wall_human": format_duration(spec.max_wall_seconds),
        "checkpoint_every_seconds": spec.checkpoint_every_seconds,
        "max_work_at_risk_seconds": min(
            spec.checkpoint_every_seconds, spec.max_wall_seconds
        ),
        "steps": spec.steps,
        "seed": spec.seed,
        "resume": spec.resume,
        "expected_gpu_minutes": round(spec.max_wall_seconds / 60.0, 2),
        "idle_gpu_minutes": 0,
    }


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        spec = load_spec(args.spec)
    except (JobSpecError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"valid": False, "reasons": [str(exc)]}))
        return 1
    print(
        json.dumps(
            {"valid": True, "reasons": [], "plan": build_plan(spec)},
            indent=2,
        )
    )
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    try:
        spec = load_spec(args.spec)
    except (JobSpecError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"valid": False, "reasons": [str(exc)]}))
        return 1
    print(json.dumps(build_plan(spec), indent=2))
    return 0


def _load_registry(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"records": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("records", [])
    return data


def cmd_record(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.job_report).read_text(encoding="utf-8"))
    registry_path = Path(args.registry)
    registry = _load_registry(registry_path)
    record = {
        "job_id": report.get("job_id"),
        "status": report.get("status"),
        "kernel_ref": args.kernel_ref,
        "run_id": args.run_id,
        "commit": args.commit,
        "wall_seconds": report.get("wall_seconds"),
        "gpu_seconds": report.get("gpu_seconds", 0.0),
        "steps_completed": report.get("steps_completed"),
        "final_checkpoint": report.get("final_checkpoint"),
        "persistence_verified": bool(report.get("persistence", {}).get("verified")),
        "resume_mode": ((report.get("resume") or {}).get("request") or {}).get("mode"),
        "continued_from_step": (
            (report.get("continuation_evidence") or {}).get("restored_step")
        ),
        "compatibility_fingerprint": (report.get("identities") or {}).get(
            "compatibility_fingerprint"
        ),
        "finished_utc": report.get("finished_utc"),
    }
    registry["records"].append(record)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def cmd_continuation_plan(args: argparse.Namespace) -> int:
    """Build the explicit resume request for a deliberately authorised follow-up.

    Unlike ``resume-plan`` (ordinary failure recovery), this path only covers
    continuing a *completed* run into a new target, and it invents no
    identity: the checkpoint hash, fingerprint and provenance are supplied
    from the source run.
    """
    from galfold.job_runtime import ResumePolicyError, ResumeRequest, plan_resume

    data = {
        "mode": args.mode,
        "policy": "required",
        "continue_from_completed": True,
        "source_sha256": args.checkpoint_sha256,
        "source_fingerprint": args.fingerprint,
        "source_job_id": args.job_id,
        "source_step": args.source_step,
        "source_run_id": args.source_run_id,
        "source_commit": args.source_commit,
        "dataset_handle": args.dataset_handle,
        "checkpoint_filename": args.checkpoint_filename,
    }
    try:
        request = ResumeRequest.from_dict(
            {k: v for k, v in data.items() if v is not None}
        )
        plan = plan_resume(
            request, source_status=args.source_status, target_steps=args.target_steps
        )
    except ResumePolicyError as exc:
        print(json.dumps({"authorised": False, "reasons": [str(exc)]}, indent=2))
        return 1
    print(
        json.dumps(
            {"authorised": True, "request": request.to_dict(), "plan": plan}, indent=2
        )
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    registry = _load_registry(Path(args.registry))
    summary = summarize_registry(registry["records"])
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_resume_plan(args: argparse.Namespace) -> int:
    registry = _load_registry(Path(args.registry))
    matching: List[Dict[str, Any]] = [
        r for r in registry["records"] if r.get("job_id") == args.job_id
    ]
    resumable = [
        r
        for r in matching
        if r.get("persistence_verified")
        and r.get("status") in {"timeout", "cancelled", "failed"}
        and r.get("final_checkpoint")
    ]
    latest = resumable[-1] if resumable else None
    plan = {
        "job_id": args.job_id,
        "attempt": len(matching) + 1,
        "resume": latest is not None,
        "checkpoint": latest.get("final_checkpoint") if latest else None,
        "resume_from_run_id": latest.get("run_id") if latest else None,
        "steps_completed": latest.get("steps_completed") if latest else 0,
        "reason": (
            "previous attempt ended without completing; final checkpoint verified"
            if latest
            else "no verified partial checkpoint to resume from"
        ),
    }
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--spec", required=True, type=Path)
    p_validate.set_defaults(func=cmd_validate)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--spec", required=True, type=Path)
    p_plan.set_defaults(func=cmd_plan)

    p_record = sub.add_parser("record")
    p_record.add_argument("--job-report", required=True, type=Path)
    p_record.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    p_record.add_argument("--kernel-ref", default=None)
    p_record.add_argument("--run-id", default=None)
    p_record.add_argument("--commit", default=None)
    p_record.set_defaults(func=cmd_record)

    p_cont = sub.add_parser("continuation-plan")
    p_cont.add_argument("--mode", choices=("continuation", "recovery"),
                        default="continuation")
    p_cont.add_argument("--job-id", required=True)
    p_cont.add_argument("--checkpoint-sha256", required=True)
    p_cont.add_argument("--fingerprint", required=True)
    p_cont.add_argument("--source-step", required=True, type=int)
    p_cont.add_argument("--target-steps", type=int, default=None)
    p_cont.add_argument("--source-status", default="completed")
    p_cont.add_argument("--source-run-id", default=None)
    p_cont.add_argument("--source-commit", default=None)
    p_cont.add_argument("--dataset-handle", default=None)
    p_cont.add_argument("--checkpoint-filename", default=None)
    p_cont.set_defaults(func=cmd_continuation_plan)

    p_report = sub.add_parser("report")
    p_report.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    p_report.set_defaults(func=cmd_report)

    p_resume = sub.add_parser("resume-plan")
    p_resume.add_argument("--job-id", required=True)
    p_resume.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    p_resume.set_defaults(func=cmd_resume_plan)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
