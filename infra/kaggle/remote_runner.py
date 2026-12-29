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
    if mode in {"runtime_smoke", "compile", "gpu_smoke", "r2_train"}:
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
    elif mode == "r2_train":
        run_command([sys.executable, "-m", "pip", "install", "."], cwd=repository)
        handle = str(RUN_CONFIG.get("r2_dataset_handle") or "")
        if handle.count("/") != 1:
            raise RuntimeError("r2_train requires one owner/slug canonical dataset handle")
        dataset_slug = handle.split("/", 1)[1]
        dataset_dir = Path("/kaggle/input") / dataset_slug
        if not (dataset_dir / "dataset_manifest.json").is_file():
            candidates = list(Path("/kaggle/input").glob("*/dataset_manifest.json"))
            matches = [p.parent for p in candidates if p.parent.name == dataset_slug]
            if len(matches) != 1:
                raise RuntimeError(f"canonical dataset manifest not found for {handle!r}")
            dataset_dir = matches[0]
        verification_path = output_dir / "r2_dataset_verification.json"
        run_command([
            sys.executable, "scripts/experiments/verify_r2_dataset.py",
            "--dataset", str(dataset_dir),
            "--out", str(verification_path),
        ], cwd=repository)
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        if verification.get("status") != "passed" or verification.get("test_partition_read") is not False:
            raise RuntimeError("private Kaggle-mounted canonical dataset failed the fail-closed R2 verification")
        # Kaggle may mount --dir-mode zip directories as galaxies.zip. The
        # verifier materializes and validates that archive into /kaggle/working.
        dataset_dir = Path(verification["dataset_root"])
        train_out = output_dir / "r2_training"
        run_command([
            sys.executable, "scripts/experiments/r2_train.py",
            "--dataset", str(dataset_dir),
            "--out", str(train_out),
            "--max-updates", "50",
            "--batch-size", "1",
            "--grad-accum", "2",
            "--eval-every-updates", "10",
            "--checkpoint-every-updates", "25",
            "--seed", "2027",
            "--device", "cuda",
            "--authorize-run",
        ], cwd=repository)
        summary_path = train_out / "r2_train_summary.json"
        if not summary_path.is_file():
            raise RuntimeError("R2 training returned without r2_train_summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "passed":
            raise RuntimeError("R2 training acceptance failed: " + str(summary.get("reasons")))
        report["r2_training"] = {
            "status": summary.get("status"),
            "parameter_count": summary.get("parameter_count"),
            "optimizer_steps": (summary.get("counters") or {}).get("optimizer_steps"),
            "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "split_membership_sha256": summary.get("split_membership_sha256"),
            "test_partition_read": summary.get("test_partition_read"),
        }
    elif mode not in {"runtime_smoke", "compile", "gpu_smoke", "r2_train"}:
        raise ValueError(f"Unsupported run mode: {mode!r}")
    # runtime_smoke/compile/gpu_smoke already ran compileall above; the
    # gpu_smoke branch additionally executed the functional smoke test.

    report["repository_checkout"] = "verified"
    report["checked_out_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repository), text=True
    ).strip()
    report["source_compile"] = (
        "passed" if mode in {"runtime_smoke", "compile", "gpu_smoke", "r2_train"}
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
