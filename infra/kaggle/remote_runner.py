"""Single-file Kaggle entrypoint. build_payload.py injects RUN_CONFIG before upload."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

RUN_CONFIG: dict[str, Any] = {}


def run_command(command: list[str], *, cwd: Path | None = None) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


def memory_gib() -> float | None:
    try:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(value.strip().split()[0])
        return round(values["MemTotal"] / (1024**2), 2) if "MemTotal" in values else None
    except (OSError, ValueError, KeyError):
        return None


def runtime_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "ram_gib": memory_gib(),
        "working_directory": str(Path.cwd()),
        "kaggle_kernel_run_type": os.getenv("KAGGLE_KERNEL_RUN_TYPE"),
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
    }
    try:
        import torch

        report["torch_version"] = torch.__version__
        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["gpu_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                report["gpus"].append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "total_memory_gib": round(properties.total_memory / (1024**3), 2),
                        "multiprocessor_count": getattr(properties, "multi_processor_count", None),
                    }
                )
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                report["gpu_memory_free_gib"] = round(free_bytes / (1024**3), 2)
                report["gpu_memory_total_gib"] = round(total_bytes / (1024**3), 2)
            except Exception as exc:
                report["gpu_memory_query_note"] = type(exc).__name__
    except Exception as exc:
        report["torch_import_error"] = f"{type(exc).__name__}: {exc}"
    try:
        total, used, free = shutil.disk_usage("/kaggle/working")
        report["working_disk_gib"] = {
            "total": round(total / (1024**3), 2),
            "used": round(used / (1024**3), 2),
            "free": round(free / (1024**3), 2),
        }
    except OSError as exc:
        report["disk_query_note"] = type(exc).__name__
    return report


def checkout_repository(destination: Path) -> Path:
    repository = str(RUN_CONFIG["repository"])
    commit = str(RUN_CONFIG["commit"])
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_command(["git", "clone", "--no-checkout", repository, str(destination)])
    run_command(["git", "fetch", "--depth", "1", "origin", commit], cwd=destination)
    run_command(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=destination)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(destination), text=True
    ).strip()
    if actual != commit:
        raise RuntimeError(f"Checkout mismatch: requested {commit}, got {actual}")
    return destination


def find_npz_root() -> Path:
    """Locate the attached TNG npz cohort under /kaggle/input.

    Kaggle dataset attachments mount under /kaggle/input/<slug>; the
    cohort may sit flat or one level down. Returns the directory holding
    the .npz files; raises when no cohort is attached.
    """
    env_root = os.getenv("GEOLIFT_NPZ_ROOT", "").strip()
    candidates = [Path(env_root)] if env_root else []
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        candidates.extend(sorted(input_root.glob("*")))
    for cand in candidates:
        if cand.is_dir() and list(cand.glob("*.npz")):
            return cand
        for nested in sorted(cand.glob("*")) if cand.is_dir() else []:
            if nested.is_dir() and list(nested.glob("*.npz")):
                return nested
    raise RuntimeError(
        "no .npz cohort found under /kaggle/input (or $GEOLIFT_NPZ_ROOT); "
        "attach the private TNG npz dataset to the kernel before submitting "
        "the geolift_train mode."
    )


def main() -> int:
    output_dir = Path("/kaggle/working/galfold-run")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "runtime_report.json"
    report = runtime_report()
    report.update(
        {
            "repository": RUN_CONFIG.get("repository"),
            "requested_commit": RUN_CONFIG.get("commit"),
            "mode": RUN_CONFIG.get("mode"),
            "accelerator_requested": RUN_CONFIG.get("accelerator"),
        }
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("GALFOLD Kaggle runtime report:")
    print(json.dumps(report, indent=2))

    if RUN_CONFIG.get("enable_gpu", True) and not report.get("cuda_available"):
        raise RuntimeError(
            "A GPU run was requested, but PyTorch reports CUDA unavailable. "
            "Inspect the runtime report and Kaggle accelerator allocation."
        )

    repository = checkout_repository(Path("/kaggle/working/GALFOLD"))
    mode = RUN_CONFIG.get("mode", "runtime_smoke")
    if mode in {"runtime_smoke", "compile", "gpu_smoke"}:
        run_command([sys.executable, "-m", "compileall", "-q", "src"], cwd=repository)
    if mode == "gpu_smoke":
        run_command([sys.executable, "-m", "pip", "install", "."], cwd=repository)
        run_command(
            [
                sys.executable, "-m", "galfold.smoke",
                "--device", "cuda", "--require-cuda",
                "--out", str(output_dir / "gpu_smoke.json"),
            ],
            cwd=repository,
        )
        smoke = json.loads(
            (output_dir / "gpu_smoke.json").read_text(encoding="utf-8")
        )
        report["gpu_smoke"] = {
            "passed": smoke.get("passed"),
            "device": smoke.get("device"),
            "gpu": smoke.get("gpu"),
            "loss_components": smoke.get("loss_components"),
            "step_wall_time_s": smoke.get("step_wall_time_s"),
        }
        if not smoke.get("passed"):
            raise RuntimeError(f"functional smoke failed: {smoke.get('reasons')}")
    if mode == "project_import":
        run_command([sys.executable, "-m", "pip", "install", "."], cwd=repository)
        run_command(
            [sys.executable, "-c", "import galfold; print('GALFOLD import: OK')"],
            cwd=repository,
        )
    elif mode == "pytest":
        run_command([sys.executable, "-m", "pip", "install", ".", "pytest"], cwd=repository)
        run_command([sys.executable, "-m", "pytest", "-q"], cwd=repository)
    elif mode == "geolift_train":
        # GeoLift-HVAE-PR GPU training + held-out evaluation.
        # The npz cohort is a Kaggle dataset attached to the kernel; its
        # files surface under /kaggle/input (flat or nested) and are
        # located here rather than hard-coded.
        run_command([sys.executable, "-m", "pip", "install", ".", "pytest"], cwd=repository)
        npz_root = find_npz_root()
        train_out = output_dir / "geolift_run"
        run_command(
            [sys.executable, "scripts/experiments/geolift_train.py",
             "--variant", "kaggle_gpu", "--root", str(npz_root),
             "--out", str(train_out), "--device", "cuda"],
            cwd=repository,
        )
        run_command(
            [sys.executable, "scripts/experiments/geolift_evaluate.py",
             "--ckpt", str(train_out / "checkpoint.pt"),
             "--root", str(npz_root), "--split", "test",
             "--out", str(output_dir / "geolift_eval_test.json"),
             "--device", "cuda"],
            cwd=repository,
        )
        summary = json.loads(
            (train_out / "summary.json").read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            (output_dir / "geolift_eval_test.json").read_text(encoding="utf-8")
        )
        report["geolift_train"] = {
            "final_epoch": summary.get("final_epoch"),
            "split_sizes": summary.get("train_start", {}).get("split_sizes"),
            "leak": summary.get("train_start", {}).get("leak"),
            "epochs_done": evaluation.get("epochs_done"),
            "steps": evaluation.get("steps"),
            "eval_split": evaluation.get("split"),
            "n_galaxies_evaluated": evaluation.get("n_galaxies"),
            "eval_aggregate": evaluation.get("aggregate"),
        }
    elif mode not in {"runtime_smoke", "compile", "gpu_smoke"}:
        raise ValueError(f"Unsupported run mode: {mode!r}")
    # runtime_smoke/compile/gpu_smoke already ran compileall above; the
    # gpu_smoke branch additionally executed the functional smoke test.

    report["repository_checkout"] = "verified"
    report["checked_out_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repository), text=True
    ).strip()
    report["source_compile"] = (
        "passed" if mode in {"runtime_smoke", "compile", "gpu_smoke"}
        else "not_requested"
    )
    report["status"] = "passed"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "run_manifest.json").write_text(
        json.dumps(RUN_CONFIG, indent=2), encoding="utf-8"
    )
    print(f"\nGALFOLD_KAGGLE_RESULT={output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        out = Path("/kaggle/working/galfold-run")
        out.mkdir(parents=True, exist_ok=True)
        (out / "failure.txt").write_text(
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
            encoding="utf-8",
        )
        print(f"GALFOLD_KAGGLE_FAILED={type(exc).__name__}: {exc}", flush=True)
        raise
