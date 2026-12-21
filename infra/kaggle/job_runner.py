"""Remote entrypoint for one bounded, on-demand GALFOLD job.

build_payload.py injects RUN_CONFIG (repository, commit, job spec) before
upload. This module is what runs *inside* the Kaggle kernel, so its exit
is what releases the GPU: there is no loop that waits, no server, no
polling and nothing kept alive after the job reaches a terminal state.

Lifecycle contract enforced here:

  1. GPU work starts only because this script was pushed to run.
  2. All work happens under a monotonic deadline taken from the spec
     (``max_wall_seconds``), leaving a finalization reserve so a
     checkpoint always lands before Kaggle's 12 h session cap.
  3. Checkpoints are written atomically to /kaggle/working (the only
     directory Kaggle persists) every ``checkpoint_every_seconds``.
  4. Final ordering: checkpoint -> fsync -> re-read/hash verify -> report.
     The process then exits immediately.
  5. Resume: if a checkpoint is mounted from the checkpoint dataset it is
     restored (model, optimizer, step, RNG) and the job continues.

Exit codes: 0 for completed/timeout/cancelled (outputs are good and must
be saved by Kaggle), 1 for a genuine failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

RUN_CONFIG: dict[str, Any] = {}

# Anchors the job budget at process start, so checkout/import/dataset setup
# is spent from the same budget the Kaggle session cap is derived from.
PROCESS_START = time.monotonic()

# Defaults match Kaggle; the env overrides exist so the same code can be
# executed end-to-end on a laptop/CI box without a GPU.
WORKDIR = Path(os.getenv("GALFOLD_JOB_WORKDIR", "/kaggle/working/galfold-job"))
SOURCE_DIR = Path(os.getenv("GALFOLD_JOB_SOURCE", "/kaggle/working/GALFOLD"))
INPUT_ROOT = Path(os.getenv("GALFOLD_JOB_INPUT_ROOT", "/kaggle/input"))


def log(message: str) -> None:
    print(f"[galfold-job] {message}", flush=True)


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def clone_source(repository: str, commit: str, destination: Path) -> None:
    """Check out the exact requested commit; nothing floating."""
    if destination.exists():
        shutil.rmtree(destination)
    subprocess.run(
        ["git", "clone", "--no-checkout", repository, str(destination)],
        check=True,
    )
    subprocess.run(
        ["git", "fetch", "--depth", "1", "origin", commit],
        cwd=str(destination),
        check=True,
    )
    subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"],
                   cwd=str(destination), check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(destination),
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if head != commit:
        raise RuntimeError(f"checkout mismatch: wanted {commit}, got {head}")


SCIENCE_SOURCE_FILES = (
    "src/galfold/models/multiview_cvae3d.py",
    "src/galfold/models/cvae3d_torch.py",
    "src/galfold/evaluation.py",
    "src/galfold/synthetic.py",
    "src/galfold/volumes.py",
    "src/galfold/job_runtime.py",
)


def science_source_hash(root: Path) -> str:
    """Identity of the scientific code a checkpoint's weights depend on."""
    digest = hashlib.sha256()
    for relative in SCIENCE_SOURCE_FILES:
        path = root / relative
        if not path.exists():
            raise RuntimeError(f"science source file missing: {relative}")
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _optimizer_steps(optimizer) -> Dict[str, int]:
    """Per-parameter optimizer step counters (proof state was restored)."""
    steps: Dict[str, int] = {}
    for index, state in enumerate(optimizer.state.values()):
        step = state.get("step")
        if step is None:
            continue
        try:
            steps[str(index)] = int(step)
        except (TypeError, ValueError):  # pragma: no cover - odd state
            continue
    return steps


def write_failure(headline: str, detail: str) -> None:
    WORKDIR.mkdir(parents=True, exist_ok=True)
    (WORKDIR / "failure.txt").write_text(f"{headline}\n{detail}\n", encoding="utf-8")


def find_mounted_checkpoints() -> Optional[Path]:
    """A checkpoint dataset is mounted read-only under /kaggle/input."""
    root = INPUT_ROOT
    if not root.exists():
        return None
    for candidate in root.rglob("checkpoints"):
        if candidate.is_dir() and any(candidate.glob("checkpoint-*")):
            return candidate
    for candidate in root.rglob("checkpoint-*.pt"):
        if candidate.is_file():
            return candidate.parent
    # A dataset may place files directly at its root.
    for candidate in root.iterdir() if root.exists() else []:
        if candidate.is_dir() and any(candidate.glob("checkpoint-*")):
            return candidate
    return None


# --------------------------------------------------------------------------
# Job body
# --------------------------------------------------------------------------


def run_job() -> int:
    commit = RUN_CONFIG["commit"]
    WORKDIR.mkdir(parents=True, exist_ok=True)

    # The project code lives in the repository, so the exact-commit checkout
    # has to happen before anything from galfold can be imported.
    source = SOURCE_DIR
    clone_source(RUN_CONFIG["repository"], commit, source)
    sys.path.insert(0, str(source / "src"))

    from galfold.job_runtime import (
        JobRuntime,
        JobSpec,
        JobSpecError,
        ResumePolicyError,
        ResumeRequest,
        append_history,
        choose_resume_checkpoint,
        compatibility_fingerprint,
        execution_fingerprint,
        plan_resume,
        sha256_file,
        source_provenance,
    )

    spec_data = RUN_CONFIG.get("job_spec")
    if not isinstance(spec_data, dict):
        log("FATAL: no job_spec in RUN_CONFIG")
        return 2
    try:
        spec = JobSpec.from_dict(dict(spec_data))
    except JobSpecError as exc:
        log(f"FATAL: invalid job spec: {exc}")
        return 2
    log(f"job {spec.job_id} commit={commit} budget={spec.max_wall_seconds}s")

    import torch

    from galfold.evaluation import prepare_tensors
    from galfold.models.multiview_cvae3d import (
        MultiviewCVAE3D,
        MultiviewConfig,
        training_objective,
    )
    from galfold.synthetic import build_dataset, split_ids

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_kwargs = spec.config.get(
        "dataset", {"n_systems": 6, "D": 16, "seed": spec.seed, "noise_frac": 0.05}
    )
    vox = int(dataset_kwargs.get("D", 16))

    # The spatial loss compares the decoder output against a D^3 target, so
    # the model's out_vox must equal the dataset side length. Derive it when
    # the spec is silent and refuse a mismatched spec loudly instead of
    # failing deep inside the objective.
    model_cfg = dict(spec.config.get("model") or {})
    if not model_cfg:
        model_cfg = {
            "out_vox": vox,
            "decoder_coarse": 4,
            "latent": 8,
            "feat_dim": 16,
            "encoder_channels": [8, 16],
            "decoder_base": 4,
            "head_hidden": 32,
            "summary_n": 2,
            "seed": spec.seed,
        }
    elif int(model_cfg.get("out_vox", vox)) != vox:
        raise RuntimeError(
            f"job spec inconsistency: model.out_vox={model_cfg.get('out_vox')} "
            f"but dataset.D={vox}; the spatial loss needs them equal"
        )

    # Objective/loss configuration is part of the compatibility identity, so
    # it must be explicit rather than hardcoded at the call site.
    objective_cfg = {
        "w_spatial": float(spec.config.get("objective", {}).get("w_spatial", 1.0)),
        "w_mass": float(spec.config.get("objective", {}).get("w_mass", 1.0)),
        "beta_kl": float(spec.config.get("objective", {}).get("beta_kl", 0.01)),
        "w_proj": float(spec.config.get("objective", {}).get("w_proj", 0.5)),
        "name": "training_objective",
    }
    optimizer_cfg = {
        "type": "Adam",
        "lr": float(spec.config.get("lr", 1e-3)),
        "betas": [0.9, 0.999],
        "eps": 1e-8,
    }
    compat_fp = compatibility_fingerprint(
        model_config=model_cfg,
        objective_config=objective_cfg,
        optimizer_config=optimizer_cfg,
        dataset_config=dataset_kwargs,
        science_source=science_source_hash(source),
        environment={
            "torch_major_minor": ".".join(torch.__version__.split(".")[:2]),
            "cuda_build_major": (torch.version.cuda or "cpu").split(".")[0],
            "device_class": "cuda" if device.type == "cuda" else "cpu",
        },
    )
    execution_fp = execution_fingerprint(spec)
    provenance = source_provenance(
        repository=RUN_CONFIG.get("repository"),
        commit=commit,
        run_id=RUN_CONFIG.get("workflow_run_id"),
        workflow=RUN_CONFIG.get("workflow"),
    )

    def refuse(reason: str, detail: str, code: int, resume_state: Dict[str, Any]) -> int:
        """Record a refusal: report first, then a human-readable failure note.

        A refused resume is a terminal, reportable outcome - never a silent
        restart at step 0 and never an untyped crash.
        """
        log(f"FATAL: {reason}: {detail}")
        write_failure(reason, detail)
        (WORKDIR / "job_report.json").write_text(
            json.dumps(
                {
                    "job_id": spec.job_id,
                    "status": "failed",
                    "terminal": True,
                    "commit": commit,
                    "refused": True,
                    "failure": reason,
                    "steps_completed": 0,
                    "final_checkpoint": None,
                    "persistence": {"verified": False},
                    "resume": resume_state,
                    "identities": {
                        "compatibility_fingerprint": compat_fp,
                        "execution_fingerprint": execution_fp,
                        "provenance": provenance,
                    },
                    "refused_after_seconds": round(
                        time.monotonic() - PROCESS_START, 3
                    ),
                },
                indent=2,
                sort_keys=True,
                default=str,
            ),
            encoding="utf-8",
        )
        return code

    cfg = MultiviewConfig.from_dict(model_cfg)
    torch.manual_seed(spec.seed)
    model = MultiviewCVAE3D(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.config.get("lr", 1e-3))
    dataset = build_dataset(**dataset_kwargs)
    splits = split_ids(dataset["system_ids"], seed=spec.seed + 1)
    tensors = prepare_tensors(dataset, {"job": splits["train"]}, dtype=torch.float32)
    batch = {k: v.to(device) for k, v in tensors["job"].items()}

    # ---- resume / continuation -----------------------------------------
    # The request is explicit and validated; nothing is guessed from the
    # environment. With policy=required a missing or incompatible
    # checkpoint fails the job instead of quietly restarting at step 0.
    initial: Dict[str, Any] = {}
    resume_report: Dict[str, Any] = {"requested": False}
    resume_config = RUN_CONFIG.get("resume")
    if resume_config:
        try:
            request = ResumeRequest.from_dict(dict(resume_config))
            plan = plan_resume(
                request,
                source_status=resume_config.get("source_status"),
                target_steps=spec.steps,
            )
        except ResumePolicyError as exc:
            return refuse(
                "resume configuration refused",
                str(exc),
                2,
                {"requested": True, "config": dict(resume_config)},
            )
        resume_report = {"requested": True, "plan": plan, "request": request.to_dict()}
        mounted = find_mounted_checkpoints()

        def read_meta(path):
            state = torch.load(path, map_location="cpu", weights_only=False)
            return {
                "job_id": state.get("job_id"),
                "compat_fingerprint": state.get("compat_fingerprint"),
                "step": state.get("step"),
                "has_model_state": isinstance(state.get("model"), dict),
                "has_optimizer_state": isinstance(state.get("optimizer"), dict),
            }

        decision = (
            choose_resume_checkpoint(mounted, request=request, read_meta=read_meta)
            if mounted is not None
            else None
        )
        if decision is None:
            resume_report["decision"] = {"accepted": False, "reason": "no mounted dataset"}
        else:
            resume_report["decision"] = decision.to_dict()
            log(f"resume selection: {decision.reason}")
        if decision is not None and decision.accepted:
            state = torch.load(decision.path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state.get("torch_cuda_rng"):
                torch.cuda.set_rng_state_all(state["torch_cuda_rng"])
            step = int(state.get("step", 0))
            restored_optimizer_steps = _optimizer_steps(optimizer)
            initial = {
                "step": step,
                "resume": {
                    "mounted_from": str(decision.path),
                    "step": step,
                    "sha256": sha256_file(decision.path),
                    "mode": request.mode,
                    "compat_fingerprint": state.get("compat_fingerprint"),
                    "provenance": state.get("provenance"),
                    "optimizer_state_loaded": bool(restored_optimizer_steps),
                },
            }
            resume_report["restored"] = initial["resume"]
            log(f"resumed from {decision.path.name} at step {step} ({request.mode})")
        elif request.policy == "required":
            return refuse(
                "resume refused",
                json.dumps(resume_report, indent=2, default=str),
                1,
                resume_report,
            )

    started = time.monotonic()

    def gpu_stats() -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "device": str(device),
            "gpu_seconds": round(time.monotonic() - started, 3),
        }
        if device.type == "cuda":
            stats.update(
                {
                    "name": torch.cuda.get_device_name(device),
                    "peak_allocated_mib": round(
                        torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2
                    ),
                    "peak_reserved_mib": round(
                        torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2
                    ),
                }
            )
        return stats

    def checkpoint_writer(payload: Dict[str, Any], step: int) -> Dict[str, Any]:
        def write(path: Path) -> None:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "torch_rng": torch.get_rng_state(),
                    "torch_cuda_rng": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                    "commit": commit,
                    "job_id": spec.job_id,
                    "compat_fingerprint": compat_fp,
                    "execution_fingerprint": execution_fp,
                    "provenance": provenance,
                    "loss_components": payload.get("progress", {}).get(
                        "loss_components"
                    ),
                },
                path,
            )

        return runtime.checkpoints.save_with_writer(step, write, suffix=".pt")

    runtime = JobRuntime(
        spec,
        WORKDIR,
        started_at=PROCESS_START,
        gpu_stats=gpu_stats,
        checkpoint_writer=checkpoint_writer,
        initial_progress=initial,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    last_progress: Dict[str, Any] = {}

    # Snapshot taken after restoration and before the first new update, so the
    # delta measures the resumed optimizer step - not a restart from scratch.
    delta_state: Dict[str, Any] = {
        "snapshot_taken": False,
        "restored_step": initial.get("step"),
        "restored_optimizer_steps": None,
        "measured": False,
    }

    def snapshot_parameters() -> Dict[str, Any]:
        # Copies live only in this process; tensors are never logged or stored.
        return {
            name: param.detach().clone()
            for name, param in model.named_parameters()
        }

    parameter_snapshot = snapshot_parameters()
    delta_state["snapshot_taken"] = True
    if initial.get("resume"):
        delta_state["restored_optimizer_steps"] = _optimizer_steps(optimizer)

    def step_fn(progress: Dict[str, Any]) -> Dict[str, Any]:
        components, _ = training_objective(
            model,
            batch["images"],
            batch["view_mask"],
            batch["target_frac"],
            batch["target_summary"],
            batch["log_mass_true"],
            w_spatial=objective_cfg["w_spatial"],
            w_mass=objective_cfg["w_mass"],
            beta_kl=objective_cfg["beta_kl"],
            w_proj=objective_cfg["w_proj"],
            clean_views=batch["clean_views"],
        )
        total = components["total"]
        if not torch.isfinite(total):
            raise RuntimeError("non-finite objective")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        step = int(progress.get("step", 0)) + 1

        if not delta_state["measured"]:
            before_snapshot = parameter_snapshot
            total_sq = 0.0
            max_abs = 0.0
            changed = 0
            finite = True
            for name, param in model.named_parameters():
                before = before_snapshot.get(name)
                if before is None:
                    continue
                diff = param.detach() - before
                if not torch.isfinite(diff).all() or not torch.isfinite(param).all():
                    finite = False
                tensor_max = float(diff.abs().max()) if diff.numel() else 0.0
                max_abs = max(max_abs, tensor_max)
                if tensor_max > 0.0:
                    changed += 1
                total_sq += float((diff.double() ** 2).sum())
            delta_state.update(
                {
                    "measured": True,
                    "first_new_step": step,
                    "restored_step": initial.get("step", 0),
                    "parameter_delta_l2": total_sq ** 0.5,
                    "parameter_delta_max_abs": max_abs,
                    "changed_tensors": changed,
                    "tensors_compared": len(before_snapshot),
                    "finite": finite,
                    "optimizer_steps_after_first_update": _optimizer_steps(optimizer),
                }
            )
            log(
                f"parameter delta after first update: l2={delta_state['parameter_delta_l2']:.6g} "
                f"max_abs={max_abs:.6g} changed={changed} finite={finite}"
            )

        result: Dict[str, Any] = {
            "step": step,
            "total": float(total.detach()),
            "loss_components": {k: float(v.detach()) for k, v in components.items()},
        }
        result["losses"] = append_history(
            progress.get("losses") or [],
            {
                "step": step,
                "total": result["total"],
                "components": result["loss_components"],
            },
        )
        last_progress.update(result)
        if spec.steps is not None and step >= spec.steps:
            result["done"] = True
        # Short (probe) jobs print every step; long jobs every 25th.
        if step % 25 == 0 or (spec.steps is not None and spec.steps <= 25):
            log(f"step {step} total={result['total']:.6f}")
        return result

    report = runtime.run(step_fn)

    # Optimization evidence: per-step totals plus the final component split.
    # Recorded from inside the kernel so the report proves the forward pass,
    # loss evaluation, backward pass and optimizer update actually ran.
    report["optimization"] = {
        "optimizer": f"Adam(lr={spec.config.get('lr', 1e-3)})",
        "steps_recorded": len(last_progress.get("losses") or []),
        "losses": last_progress.get("losses") or [],
        "final_step": last_progress.get("step"),
        "final_total": last_progress.get("total"),
        "final_components": last_progress.get("loss_components"),
    }
    report["commit"] = commit
    report["identities"] = {
        "compatibility_fingerprint": compat_fp,
        "execution_fingerprint": execution_fp,
        "provenance": provenance,
        "compatibility_components": {
            "model": model_cfg,
            "objective": objective_cfg,
            "optimizer": optimizer_cfg,
            "dataset": dataset_kwargs,
        },
    }
    report["resume"] = resume_report
    report["continuation_evidence"] = delta_state
    report["continuation_evidence"]["checkpoint_written"] = bool(
        report.get("final_checkpoint")
    )
    if initial.get("step") is not None and delta_state.get("measured"):
        report["continuation_evidence"]["step_advance"] = {
            "from": int(initial.get("step", 0)),
            "to": int(delta_state.get("first_new_step") or 0),
        }
    report["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "kaggle_kernel_run_type": os.getenv("KAGGLE_KERNEL_RUN_TYPE"),
    }
    report["checkpoint_dir"] = str(WORKDIR / "checkpoints")

    # Re-write the report now that commit/fingerprint/environment exist.
    report_path = WORKDIR / "job_report.json"
    tmp = report_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, report_path)

    # Compatibility with verify_runtime_report.py (existing gate).
    compat = {
        "status": "passed" if report["status"] in {"completed", "timeout"} else "failed",
        "timestamp_utc": report["finished_utc"],
        "mode": "job",
        "job_id": spec.job_id,
        "job_status": report["status"],
        "gpu_seconds": report["gpu_seconds"],
        "steps_completed": report["steps_completed"],
        "final_checkpoint": report["final_checkpoint"],
        "persistence": report["persistence"],
        "commit": commit,
        "environment": report["environment"],
        "compatibility_fingerprint": compat_fp,
        "continuation_evidence": report["continuation_evidence"],
        "resume": report["resume"],
    }
    (WORKDIR / "runtime_report.json").write_text(
        json.dumps(compat, indent=2, sort_keys=True), encoding="utf-8"
    )

    log(
        f"job {spec.job_id} finished status={report['status']} "
        f"steps={report['steps_completed']} wall={report['wall_seconds']}s "
        f"gpu={report['gpu_seconds']}s checkpoints={len(report['checkpoints'])}"
    )
    log("exiting now; the session and its GPU are released on exit")
    return 0 if report["status"] in {"completed", "timeout", "cancelled"} else 1


def main() -> int:
    try:
        return run_job()
    except Exception:  # noqa: BLE001 - last-resort failure record
        traceback.print_exc()
        WORKDIR.mkdir(parents=True, exist_ok=True)
        (WORKDIR / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        (WORKDIR / "job_report.json").write_text(
            json.dumps(
                {
                    "job_id": (RUN_CONFIG.get("job_spec") or {}).get("job_id"),
                    "status": "failed",
                    "terminal": True,
                    "persistence": {"verified": False},
                    "commit": RUN_CONFIG.get("commit"),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
