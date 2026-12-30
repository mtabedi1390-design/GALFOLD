"""Single-file Kaggle entrypoint. build_payload.py injects RUN_CONFIG before upload."""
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


def kaggle_secret_probe(name: str) -> str:
    """Whether a Kaggle Notebook Secret ``name`` is attached to this kernel.

    Reports presence only. The value is never returned, logged or written.
    """
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except Exception as exc:  # not on Kaggle / add-on absent
        return f"unavailable ({type(exc).__name__})"
    try:
        value = UserSecretsClient().get_secret(name)
    except Exception as exc:
        return f"absent ({type(exc).__name__})"
    return "present" if value else "present_but_empty"




def read_kaggle_secret(name: str) -> str:
    """Read a Kaggle Notebook Secret without logging or persisting its value."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        value = UserSecretsClient().get_secret(name)
    except Exception as exc:
        raise RuntimeError(
            f"Required Kaggle Notebook Secret {name!r} is unavailable. "
            "Add it in the notebook's Secrets settings; the secret value is never logged."
        ) from exc
    if not value:
        raise RuntimeError(
            f"Required Kaggle Notebook Secret {name!r} is empty. "
            "Set a non-empty secret in the notebook's Secrets settings."
        )
    return str(value)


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


def discover_data_tier(input_root: Path, expect: str | None = None) -> tuple[str, str | None, list[str]]:
    """Discover the data tier from the attached inputs, never assuming it.

    Precedence: attached canonical cutouts (.hdf5) > retained npz cohort > the
    labelled synthetic-native population. With ``expect`` set the run fails
    closed when that tier is not attached: real data is never silently
    replaced by synthetic data.
    """
    attached = sorted(p_.name for p_ in input_root.iterdir()) if input_root.is_dir() else []
    tier, root = "synthetic_native", None
    candidates = ([Path(os.getenv("GEOLIFT_DATA_ROOT", ""))] if os.getenv("GEOLIFT_DATA_ROOT") else []) + \
                 ([input_root] + sorted(input_root.glob("*")) if input_root.is_dir() else [])
    for cand in candidates:
        if cand.is_dir() and list(cand.glob("*.hdf5")):
            tier, root = "tng50_raw_cutout", str(cand); break
        if cand.is_dir() and list(cand.glob("*.npz")):
            tier, root = "tng50_npz", str(cand)
    if expect and tier != expect:
        raise RuntimeError(
            f"data tier {tier!r} does not match the expected {expect!r}; attached inputs: {attached}. "
            "Refusing to run: real data is never substituted by synthetic data.")
    return tier, root, attached


def find_resume_checkpoint(input_root: Path) -> Path | None:
    """A prior run's geolift_checkpoint_last.pt attached as a Kaggle input, if any."""
    if not input_root.is_dir():
        return None
    for cand in sorted(input_root.glob("*")):
        for hit in (cand / "geolift_checkpoint_last.pt",):
            if hit.is_file():
                return hit
        for hit in sorted(cand.glob("*/geolift_checkpoint_last.pt")):
            if hit.is_file():
                return hit
    return None


def validate_tng_cohort(root: Path) -> dict[str, Any]:
    """Verify the complete immutable cohort and every HDF5 checksum before training."""
    manifest_path = root / "manifest.json"
    validation_path = root / "dataset_validation.json"
    if not manifest_path.is_file() or not validation_path.is_file():
        raise RuntimeError("TNG cohort requires manifest.json and dataset_validation.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    expected = int(manifest.get("requested", -1))
    records = manifest.get("galaxies") or {}
    files = sorted(p for p in root.glob("*.hdf5") if p.stem.isdigit())
    acquired = {sid: rec for sid, rec in records.items()
                if rec.get("status") in ("acquired", "cached")}
    if expected < 1 or manifest.get("acquired") != expected or manifest.get("failed") != 0:
        raise RuntimeError(
            f"incomplete TNG cohort manifest: requested={expected}, "
            f"acquired={manifest.get('acquired')}, failed={manifest.get('failed')}"
        )
    if len(records) != expected or len(acquired) != expected or len(files) != expected:
        raise RuntimeError(
            f"TNG cohort count mismatch: records={len(records)}, acquired_records={len(acquired)}, "
            f"HDF5_files={len(files)}, expected={expected}"
        )
    if validation.get("passed") is not True or validation.get("galaxies_checked") != expected:
        raise RuntimeError("dataset_validation.json does not certify the complete expected cohort")
    checked = 0
    for path in files:
        rec = acquired.get(path.stem)
        if rec is None or not rec.get("sha256"):
            raise RuntimeError(f"missing acquired manifest record or SHA-256 for {path.name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != rec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}")
        checked += 1
    return {"requested": expected, "acquired": expected, "hdf5_files": len(files),
            "sha256_verified": checked, "dataset_validation_passed": True}


def pretrain_validation(tier: str, root: str | None, repository: Path) -> dict[str, Any]:
    """Runtime facts verified BEFORE training: GPU, CUDA/PyTorch, memory, data mount,
    HDF5 readability, loader throughput, mixed-precision support, checkpoint dir, budget."""
    v: dict[str, Any] = {"data_tier": tier, "data_root": root}
    try:
        import torch
        v["torch_version"] = torch.__version__
        v["cuda_version"] = torch.version.cuda
        v["cudnn_version"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        v["cuda_available"] = bool(torch.cuda.is_available())
        v["gpu_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            v["gpu_name"] = torch.cuda.get_device_name(0)
            v["gpu_memory_total_gib"] = round(total_b / (1024 ** 3), 2)
            v["gpu_memory_free_gib"] = round(free_b / (1024 ** 3), 2)
        v["amp_fp16_supported"] = bool(torch.cuda.is_available())
        v["amp_bf16_supported"] = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device: the GPU training mode requires a GPU")
    except Exception as exc:
        raise RuntimeError(f"GPU validation failed: {type(exc).__name__}: {exc}") from exc
    v["checkpoint_dir"] = "/kaggle/working/galfold-run/geolift_run"
    v["runtime_budget_s"] = RUN_CONFIG.get("time_budget_s", 2400)
    if tier in ("tng50_raw_cutout", "tng50_npz") and root:
        files = sorted(Path(root).glob("*.hdf5" if tier == "tng50_raw_cutout" else "*.npz"))
        v["data_files"] = len(files)
        v["dataset_mount_exists"] = Path(root).is_dir()
        if tier == "tng50_raw_cutout":
            v["cohort_manifest_validation"] = validate_tng_cohort(Path(root))
        try:
            import h5py
            with h5py.File(files[0], "r") as fh:
                v["hdf5_readable"] = True
                v["hdf5_first_file"] = {"name": files[0].name, "keys": sorted(fh.keys())[:8],
                                        "n_genuine_stars": int(fh["Masses_Msun"].shape[0]) if "Masses_Msun" in fh else None}
        except Exception as exc:
            raise RuntimeError(f"HDF5 validation failed on {files[0] if files else None}: {type(exc).__name__}: {exc}") from exc
        try:
            t0 = time.time()
            n = 0
            from galfold.geolift.data import RawCutoutDataset  # noqa: WPS433
            ds = RawCutoutDataset(root, split="train", target_grid=int(RUN_CONFIG.get("grid", 32)),
                                  image_size=int(RUN_CONFIG.get("image_size", 64)),
                                  half_extent=float(RUN_CONFIG.get("half_extent_kpc", 24.0)))
            for i in range(min(8, len(ds))):
                item = ds[i]
                n += int(item["particles"].n_stars)
            dt = max(time.time() - t0, 1e-6)
            v["loader_throughput"] = {"galaxies": min(8, len(ds)), "seconds": round(dt, 2),
                                     "galaxies_per_s": round(min(8, len(ds)) / dt, 3), "stars_loaded": n}
            v["split_sizes_train_set"] = {"n_train": len(ds)}
        except Exception as exc:
            raise RuntimeError(f"data loader validation failed: {type(exc).__name__}: {exc}") from exc
    return v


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
        # GeoLift-HVAE-PR GPU training + held-out STUDENT evaluation (v2).
        # Data tier is discovered, never assumed: attached canonical cutouts
        # (.hdf5, SFT>0 enforced) > retained npz cohort > the labelled
        # synthetic-native population generated deterministically on the kernel.
        run_command([sys.executable, "-m", "pip", "install", ".", "pytest"], cwd=repository)
        input_root = Path("/kaggle/input")
        direct_acquisition = None
        if RUN_CONFIG.get("direct_tng_acquisition", False):
            if RUN_CONFIG.get("expect_data_tier") != "tng50_raw_cutout":
                raise RuntimeError("direct TNG acquisition requires expect_data_tier='tng50_raw_cutout'")
            tng_key = read_kaggle_secret("TNG_API_KEY")
            child_env = os.environ.copy()
            child_env["TNG_API_KEY"] = tng_key
            del tng_key
            acquisition_root = output_dir / "tng_cutouts"
            raw_root = output_dir / "tng_raw"
            acquisition_root.mkdir(parents=True, exist_ok=True)
            raw_root.mkdir(parents=True, exist_ok=True)
            acquire_cmd = [
                sys.executable, "scripts/data/acquire_tng_cohort.py",
                "--out", str(acquisition_root), "--raw-dir", str(raw_root),
                "--cohort-size", str(RUN_CONFIG.get("cohort_size", 200)),
                "--seed", str(RUN_CONFIG.get("cohort_seed", 20261228)),
                "--workers", str(RUN_CONFIG.get("acquisition_workers", 4)),
            ]
            print(
                "Starting direct TNG50-1 acquisition inside Kaggle: "
                f"cohort={RUN_CONFIG.get('cohort_size', 200)}, "
                f"workers={RUN_CONFIG.get('acquisition_workers', 4)}",
                flush=True,
            )
            try:
                acquisition_proc = subprocess.run(
                    acquire_cmd, cwd=str(repository), env=child_env, check=False
                )
            finally:
                child_env.pop("TNG_API_KEY", None)
                del child_env
            if acquisition_proc.returncode != 0:
                raise RuntimeError(
                    "Direct TNG acquisition failed with exit code "
                    f"{acquisition_proc.returncode}; inspect the acquisition log and "
                    "dataset_validation.json. Training was not started."
                )
            direct_manifest = json.loads((acquisition_root / "manifest.json").read_text(encoding="utf-8"))
            direct_validation = json.loads(
                (acquisition_root / "dataset_validation.json").read_text(encoding="utf-8")
            )
            # Preserve compact, inspectable evidence in Kaggle kernel outputs.
            # The HDF5 cohort itself remains inside this Kaggle runtime/input.
            shutil.copy2(acquisition_root / "manifest.json", output_dir / "direct_tng_manifest.json")
            shutil.copy2(
                acquisition_root / "dataset_validation.json",
                output_dir / "direct_tng_validation.json",
            )
            direct_acquisition = {
                "location": str(acquisition_root),
                "requested": direct_manifest.get("requested"),
                "acquired": direct_manifest.get("acquired"),
                "failed": direct_manifest.get("failed"),
                "workers": direct_manifest.get("acquisition_workers"),
                "elapsed_s": direct_manifest.get("elapsed_s"),
                "validation_passed": direct_validation.get("passed"),
                "validation_problems": direct_validation.get("problems"),
                "secret_name": "TNG_API_KEY",
                "secret_value_logged": False,
            }
            tier, root, attached = discover_data_tier(
                acquisition_root, "tng50_raw_cutout"
            )
        else:
            tier, root, attached = discover_data_tier(
                input_root, RUN_CONFIG.get("expect_data_tier")
            )
        validation = pretrain_validation(tier, root, repository)
        resume_ckpt = find_resume_checkpoint(input_root) if RUN_CONFIG.get("resume_from_attached", True) else None
        print("\nGEOLIFT_PRETRAIN_VALIDATION=" + json.dumps(validation, default=str), flush=True)
        tests = {"status": "not_run"}
        if RUN_CONFIG.get("run_tests", True):
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/geolift"], cwd=str(repository),
                                  capture_output=True, text=True)
            tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
            tests = {"status": "passed" if proc.returncode == 0 else "failed", "summary": tail[0],
                     "command": "python -m pytest -q tests/geolift"}
            print(f"\nGEOLIFT_TESTS={json.dumps(tests)}", flush=True)
        train_out = output_dir / "geolift_run"
        cmd = [sys.executable, "scripts/experiments/geolift_train.py", "--variant", "kaggle_gpu",
               "--out", str(train_out), "--device", "cuda",
               "--time-budget-s", str(RUN_CONFIG.get("time_budget_s", 2400)),
               "--n-galaxies", str(RUN_CONFIG.get("n_galaxies", 1500)),
               "--max-particles", str(RUN_CONFIG.get("max_particles", 300000)),
               "--n-views", str(RUN_CONFIG.get("n_views", 3)),
               "--eval-max-galaxies", "48"]
        if root is not None:
            cmd += ["--data-tier", "cutout" if tier == "tng50_raw_cutout" else "npz", "--root", root]
        else:
            cmd += ["--data-tier", "synthetic"]
        for key, flag in (("half_extent_kpc", "--half-extent"), ("batch_size", "--batch-size"),
                          ("lr", "--lr"), ("width", "--width"), ("epochs", "--epochs"),
                          ("grid", "--grid"), ("image_size", "--image-size")):
            if RUN_CONFIG.get(key) is not None:
                cmd += [flag, str(RUN_CONFIG[key])]
        if resume_ckpt is not None:
            cmd += ["--resume-from", str(resume_ckpt)]  # never restart from zero when a valid checkpoint exists
        run_command(cmd, cwd=repository)
        summary = json.loads((train_out / "summary.json").read_text(encoding="utf-8"))
        evaluation = json.loads((train_out / "eval_test.json").read_text(encoding="utf-8")) \
            if (train_out / "eval_test.json").exists() else {}
        # surface artefacts for the control plane (downloaded by file pattern)
        for name in ("summary.json", "eval_test.json", "checkpoint_best.pt", "checkpoint_last.pt",
                     "loss_curves.csv", "dataset_info.json"):
            if (train_out / name).exists():
                shutil.copy(train_out / name, output_dir / f"geolift_{name}")
        if (train_out / "events.jsonl").exists():
            shutil.copy(train_out / "events.jsonl", output_dir / "geolift_events.jsonl")
            lines = (train_out / "events.jsonl").read_text(encoding="utf-8").splitlines()
            (output_dir / "geolift_events_tail.jsonl").write_text("\n".join(lines[-400:]) + "\n", encoding="utf-8")
        report["geolift_train"] = {
            "data_tier": summary.get("data_tier"), "attached_kaggle_inputs": attached,
            "pretrain_validation": validation, "resume_checkpoint": str(resume_ckpt) if resume_ckpt else None,
            "grad_nonfinite_skipped": summary.get("grad_nonfinite_skipped"),
            "batches_verified_real": summary.get("batches_verified_real"),
            "loss_curves": summary.get("loss_curves"),
            # presence-only probe: is the TNG key attached to the kernel as a Kaggle secret?
            "kaggle_notebook_secret_TNG_API_KEY": kaggle_secret_probe("TNG_API_KEY"),
            "direct_tng_acquisition": direct_acquisition,
            "data_root": root,
            "tests": tests, "steps": summary.get("steps"), "epochs_requested": RUN_CONFIG.get("epochs"),
            "stopped": summary.get("stopped"), "wall_s": summary.get("wall_s"),
            "gpu": summary.get("gpu"), "gpu_mem_max_mb": summary.get("gpu_mem_max_mb"),
            "params": (summary.get("params") or {}).get("total"),
            "best": summary.get("best"), "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "eval_aggregate": (evaluation.get("aggregate") or summary.get("eval_aggregate")),
            "eval_baselines_and_ablations": evaluation.get("baselines_and_ablations"),
            "eval_n_galaxies": (evaluation.get("aggregate") or {}).get("n_galaxies"),
            "evidence": "GPU-EXECUTED + TRAINED on the declared tier; synthetic_native is NOT real data",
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
