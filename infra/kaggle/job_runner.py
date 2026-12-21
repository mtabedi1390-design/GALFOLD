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
        append_history,
        choose_resume_checkpoint,
        job_fingerprint,
        sha256_file,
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

    cfg = MultiviewConfig.from_dict(model_cfg)
    torch.manual_seed(spec.seed)
    model = MultiviewCVAE3D(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.config.get("lr", 1e-3))
    dataset = build_dataset(**dataset_kwargs)
    splits = split_ids(dataset["system_ids"], seed=spec.seed + 1)
    tensors = prepare_tensors(dataset, {"job": splits["train"]}, dtype=torch.float32)
    batch = {k: v.to(device) for k, v in tensors["job"].items()}

    # ---- resume -------------------------------------------------------
    resumed_entries: list[dict[str, Any]] = []
    initial: Dict[str, Any] = {}
    resume_meta = RUN_CONFIG.get("resume") or {}
    mounted = find_mounted_checkpoints()
    if spec.resume and mounted is not None:
        def read_meta(path):
            state = torch.load(path, map_location="cpu", weights_only=False)
            return {"job_id": state.get("job_id"), "fingerprint": state.get("fingerprint")}

        chosen, reason = choose_resume_checkpoint(
            mounted,
            job_id=spec.job_id,
            expected_sha256=resume_meta.get("expected_sha256"),
            read_meta=read_meta,
        )
        log(f"resume selection: {reason}")
        if chosen is not None:
            try:
                state = torch.load(chosen, map_location=device, weights_only=False)
                # Identity is re-checked against the loaded payload, not the name.
                if state.get("job_id") != spec.job_id:
                    raise RuntimeError(
                        f"checkpoint job_id {state.get('job_id')!r} != {spec.job_id!r}"
                    )
                expected_fp = resume_meta.get("fingerprint")
                if expected_fp and state.get("fingerprint") != expected_fp:
                    raise RuntimeError("checkpoint fingerprint does not match this job")
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                torch.set_rng_state(state["torch_rng"])
                if device.type == "cuda" and state.get("torch_cuda_rng"):
                    torch.cuda.set_rng_state_all(state["torch_cuda_rng"])
                step = int(state.get("step", 0))
                if spec.steps is not None and step >= spec.steps:
                    raise RuntimeError(
                        f"checkpoint step {step} already reached target {spec.steps}"
                    )
                initial = {
                    "step": step,
                    "resume": {
                        "mounted_from": str(chosen),
                        "step": step,
                        "sha256": sha256_file(chosen),
                        "selection": reason,
                    },
                }
                log(f"resumed from {chosen.name} at step {step}")
            except Exception as exc:  # noqa: BLE001 - resume must not be fatal
                log(f"resume skipped ({type(exc).__name__}: {exc})")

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
                    "fingerprint": fingerprint,
                    "loss_components": payload.get("progress", {}).get(
                        "loss_components"
                    ),
                },
                path,
            )

        return runtime.checkpoints.save_with_writer(step, write, suffix=".pt")

    fingerprint = job_fingerprint(spec, {"commit": commit, "dataset": dataset_kwargs})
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

    def step_fn(progress: Dict[str, Any]) -> Dict[str, Any]:
        components, _ = training_objective(
            model,
            batch["images"],
            batch["view_mask"],
            batch["target_frac"],
            batch["target_summary"],
            batch["log_mass_true"],
            w_spatial=1.0,
            w_mass=1.0,
            beta_kl=0.01,
            w_proj=0.5,
            clean_views=batch["clean_views"],
        )
        total = components["total"]
        if not torch.isfinite(total):
            raise RuntimeError("non-finite objective")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        step = int(progress.get("step", 0)) + 1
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
    report["fingerprint"] = fingerprint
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
