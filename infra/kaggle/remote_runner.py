"""Single-file Kaggle entrypoint. build_payload.py injects RUN_CONFIG before upload."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

RUN_CONFIG: dict[str, Any] = {}
T_KERNEL_START = time.time()
# Kaggle layout by default; environment overrides exist for local simulations only.
WORKDIR = Path(os.environ.get("GALFOLD_KERNEL_WORKDIR", "/kaggle/working"))
TMPDIR = Path(os.environ.get("GALFOLD_KERNEL_TMPDIR", "/kaggle/tmp"))


class GpuSampler:
    """Sample GPU utilization and memory use while a command runs (nvidia-smi, 5 s cadence)."""

    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _once(self) -> dict | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
            rows = [r.split(",") for r in out.stdout.strip().splitlines() if r.strip()]
            if not rows:
                return None
            per_gpu = [{"index": int(r[0]), "utilization_pct": float(r[1]), "memory_used_mib": float(r[2]),
                        "memory_total_mib": float(r[3])} for r in rows]
            return {"t": time.time(), "gpus": per_gpu}
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._once()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, name="gpu-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        return False

    def summary(self) -> dict | None:
        if not self.samples:
            return None
        out = {"samples": len(self.samples), "interval_s": self.interval_s, "gpus": []}
        index = {g["index"] for s in self.samples for g in s["gpus"]}
        for i in sorted(index):
            util = sorted(g["utilization_pct"] for s in self.samples for g in s["gpus"] if g["index"] == i)
            mem = [g["memory_used_mib"] for s in self.samples for g in s["gpus"] if g["index"] == i]
            total = next((g["memory_total_mib"] for s in self.samples for g in s["gpus"] if g["index"] == i), None)
            out["gpus"].append({"index": i, "utilization_mean_pct": sum(util) / len(util),
                                "utilization_p50_pct": util[len(util) // 2],
                                "utilization_p90_pct": util[int(0.9 * (len(util) - 1))],
                                "utilization_max_pct": util[-1],
                                "memory_used_max_mib": max(mem), "memory_total_mib": total})
        return out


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


def _save_report(report: dict[str, Any], path: Path) -> None:
    """Write the runtime report atomically; called after every stage so partial evidence survives a crash."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def choose_cohort_root(preferred: str) -> Path:
    """Directory for the HDF5 cohort: the ephemeral disk by default (not saved, no 20 GB cap)."""
    candidates = [TMPDIR / "galfold", WORKDIR / "galfold-cohort"] \
        if preferred == "tmp" else [WORKDIR / "galfold-cohort", TMPDIR / "galfold"]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(str(cand)).free > 5 * 1024 ** 3:
                return cand
        except OSError:
            continue
    raise RuntimeError("no storage location with >= 5 GiB free for the TNG cohort")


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


# ---- multi-session acquisition: immutable cohort parts --------------------------
# A 1,000-galaxy cohort does not fit one kernel session (measured ~95 s of worker
# time per galaxy). Each acquisition session therefore persists its NEW galaxies as
# a private Kaggle dataset ("part"): <sid>.hdf5 plus part.json with the per-galaxy
# records (SHA-256, counts, provenance). Later sessions attach the earlier parts
# (dataset_sources), resume from them (nothing is downloaded twice) and a training
# session assembles the complete cohort from the parts without any TNG credential.
PART_FILE = "part.json"


def assemble_cohort_parts(input_root: Path, run_config: dict[str, Any]) -> dict[str, Any] | None:
    """Merge the cohort parts attached under /kaggle/input.

    Keeps parts whose cohort size, seed and storage dtype match the run and whose
    candidate lists are identical; refuses conflicting records or files for the same
    subhalo. Returns {"galaxies": {sid: record}, "files": {sid: path}, "parts": [handles],
    "candidate_subhalo_ids": [...], "primary_subhalo_ids": [...]} or None.
    """
    if not input_root.is_dir():
        return None
    parts = []
    for d in sorted(input_root.iterdir()):
        meta = d / PART_FILE
        if d.is_dir() and meta.is_file():
            parts.append((d, json.loads(meta.read_text(encoding="utf-8"))))
    if not parts:
        return None
    galaxies: dict[str, Any] = {}
    files: dict[str, Path] = {}
    candidates: list | None = None
    for d, meta in parts:
        for key in ("cohort_size", "cohort_seed", "storage_dtype"):
            want = run_config.get(key, "float32" if key == "storage_dtype" else -1)
            have = meta[key] if key == "storage_dtype" else int(meta[key])
            if have != (want if key == "storage_dtype" else int(want)):
                raise RuntimeError(f"cohort part {d.name} has {key}={meta[key]!r}, run has {want!r}")
        if candidates is None:
            candidates = list(meta["candidate_subhalo_ids"])
        elif candidates != list(meta["candidate_subhalo_ids"]):
            raise RuntimeError(f"cohort part {d.name} was built from a different candidate list")
        for sid, rec in (meta.get("galaxies") or {}).items():
            f = d / f"{sid}.hdf5"
            if not f.is_file():
                raise RuntimeError(f"cohort part {d.name} lists subhalo {sid} without its HDF5 file")
            if sid in galaxies and galaxies[sid].get("sha256") != rec.get("sha256"):
                raise RuntimeError(f"conflicting records for subhalo {sid} across cohort parts")
            galaxies.setdefault(sid, rec)
            files.setdefault(sid, f)
    return {"galaxies": galaxies, "files": files, "parts": [d.name for d, _ in parts],
            "candidate_subhalo_ids": candidates or [], "primary_subhalo_ids": list(parts[0][1].get("primary_subhalo_ids") or [])}


def seed_acquisition_dir(acquisition_root: Path, assembled: dict[str, Any]) -> int:
    """Expose the attached parts to the acquisition script as a resumable manifest.

    The catalogs are linked (inputs are read-only) and a manifest in the script's own
    schema marks them as previously acquired; the script's resume path re-verifies
    every SHA-256 and the strict schema before reusing them. Returns the count.
    """
    acquisition_root.mkdir(parents=True, exist_ok=True)
    for sid, f in assembled["files"].items():
        link = acquisition_root / f"{sid}.hdf5"
        if not link.exists():
            os.symlink(f, link)
    n = int(len(assembled["galaxies"]))
    manifest = {
        "requested": int(RUN_CONFIG.get("cohort_size", 200)),
        "cohort_size_requested": int(RUN_CONFIG.get("cohort_size", 200)),
        "simulation": "TNG50-1", "snapshot": 99,
        "cohort_subhalo_ids": sorted(assembled["galaxies"], key=int),
        "primary_subhalo_ids": assembled["primary_subhalo_ids"],
        "candidate_subhalo_ids": assembled["candidate_subhalo_ids"],
        "acquired": n, "failed": max(0, int(RUN_CONFIG.get("cohort_size", 200)) - n),
        "galaxies": {sid: {**rec, "status": "acquired"} for sid, rec in assembled["galaxies"].items()},
        "rejected": {}, "substitutions": [],
        "acquisition_workers": int(RUN_CONFIG.get("acquisition_workers", 4)),
        "request_interval_s": float(RUN_CONFIG.get("request_interval_s", 0.25)),
        "storage_dtype": RUN_CONFIG.get("storage_dtype", "float32"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeded_from_parts": assembled["parts"],
    }
    (acquisition_root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return n


def write_cohort_part(acquisition_root: Path, manifest: dict, seeded: set, complete: bool) -> dict | None:
    """part.json for the galaxies acquired in THIS session (regular files only)."""
    new = {sid: rec for sid, rec in (manifest.get("galaxies") or {}).items()
           if sid not in seeded and rec.get("status") in ("acquired", "cached")
           and not (acquisition_root / f"{sid}.hdf5").is_symlink()}
    if not new:
        return None
    part = {"format": 1, "cohort_size": int(manifest.get("requested", -1)),
            "cohort_seed": int(RUN_CONFIG.get("cohort_seed", 20261228)),
            "storage_dtype": manifest.get("storage_dtype"),
            "candidate_subhalo_ids": manifest.get("candidate_subhalo_ids"),
            "primary_subhalo_ids": manifest.get("primary_subhalo_ids"),
            "galaxies": new,
            "session": {"new_galaxies": len(new), "cohort_complete": bool(complete),
                        "kernel_commit": os.environ.get("GITHUB_SHA") or RUN_CONFIG.get("commit"),
                        "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
    (acquisition_root / PART_FILE).write_text(json.dumps(part, indent=1), encoding="utf-8")
    return part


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
        if RUN_CONFIG.get("enable_gpu", True) and not torch.cuda.is_available():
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
    output_dir = WORKDIR / "galfold-run"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "runtime_report.json"
    report = runtime_report()
    report.update(
        {
            "repository": RUN_CONFIG.get("repository"),
            "requested_commit": RUN_CONFIG.get("commit"),
            "mode": RUN_CONFIG.get("mode"),
            "accelerator_requested": RUN_CONFIG.get("accelerator"),
            "kernel_run_timeout_seconds": RUN_CONFIG.get("kernel_run_timeout_seconds", 14400),
            "run_config": {k: v for k, v in RUN_CONFIG.items() if k != "repository"},
            "stage": "runtime_report",
        }
    )
    if RUN_CONFIG.get("direct_tng_acquisition", False):
        # presence-only probe, recorded before anything else can fail
        report["kaggle_notebook_secret_TNG_API_KEY"] = kaggle_secret_probe("TNG_API_KEY")
    _save_report(report, report_path)
    print("GALFOLD Kaggle runtime report:")
    print(json.dumps(report, indent=2))

    device = str(RUN_CONFIG.get("device", "cuda"))
    variant = str(RUN_CONFIG.get("variant", "kaggle_gpu"))
    if RUN_CONFIG.get("enable_gpu", True) and not report.get("cuda_available"):
        raise RuntimeError(
            "A GPU run was requested, but PyTorch reports CUDA unavailable. "
            "Inspect the runtime report and Kaggle accelerator allocation."
        )

    repository = checkout_repository(WORKDIR / "GALFOLD")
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
        # Data tier is discovered, never assumed: with direct TNG acquisition
        # the kernel downloads the validated cohort itself (canonical cutouts,
        # .hdf5, SFT>0 enforced); otherwise attached inputs are discovered.
        run_command([sys.executable, "-m", "pip", "install", ".", "pytest"], cwd=repository)
        input_root = Path("/kaggle/input")
        direct_acquisition = None
        acquisition_elapsed_s = None
        if RUN_CONFIG.get("direct_tng_acquisition", False):
            if RUN_CONFIG.get("expect_data_tier") != "tng50_raw_cutout":
                raise RuntimeError("direct TNG acquisition requires expect_data_tier='tng50_raw_cutout'")
            # The HDF5 cohort lives on the EPHEMERAL disk by default (/kaggle/tmp, not part
            # of the saved kernel output, which is capped at 20 GB); an acquisition session
            # uses the saved working directory so its new galaxies can be persisted. Every
            # piece of evidence (manifests, SHA-256 per galaxy, validation) is copied to the
            # saved output directory.
            cohort_root = choose_cohort_root(str(RUN_CONFIG.get("cohort_location", "tmp")))
            acquisition_root = cohort_root / "tng_cutouts"
            raw_root = cohort_root / "tng_raw"
            acquisition_root.mkdir(parents=True, exist_ok=True)
            raw_root.mkdir(parents=True, exist_ok=True)
            free_gib = shutil.disk_usage(str(cohort_root)).free / 1024 ** 3
            report["cohort_storage"] = {"root": str(acquisition_root), "free_gib_at_start": round(free_gib, 2),
                                        "storage_dtype": RUN_CONFIG.get("storage_dtype", "float32")}
            print(f"Cohort storage: {acquisition_root} (free {free_gib:.1f} GiB)", flush=True)
            assembled = assemble_cohort_parts(input_root, RUN_CONFIG)
            seeded: set = set()
            if assembled is not None:
                seeded = set(assembled["galaxies"])
                n_seeded = seed_acquisition_dir(acquisition_root, assembled)
                print(f"Cohort parts attached: {assembled['parts']} -> {n_seeded} verified galaxies seeded "
                      f"(resume; nothing already acquired is downloaded again)", flush=True)
            cohort_size = int(RUN_CONFIG.get("cohort_size", 200))
            max_new = int(RUN_CONFIG.get("acquire_max_new", 0) or 0)
            data_source = "attached_cohort_parts" if (assembled is not None and len(seeded) >= cohort_size and not max_new) else "direct_tng_acquisition"
            child_env = os.environ.copy()
            if data_source == "direct_tng_acquisition":
                probe = kaggle_secret_probe("TNG_API_KEY")
                report["kaggle_notebook_secret_TNG_API_KEY"] = probe
                _save_report(report, report_path)
                print(f"TNG_API_KEY notebook secret: {probe} (presence only; value never logged)", flush=True)
                tng_key = read_kaggle_secret("TNG_API_KEY")
                child_env["TNG_API_KEY"] = tng_key
                del tng_key
            else:
                # the complete cohort is attached: no TNG credential is needed or read
                report["kaggle_notebook_secret_TNG_API_KEY"] = "not needed (complete cohort attached)"
            acquire_cmd = [
                sys.executable, "scripts/data/acquire_tng_cohort.py",
                "--out", str(acquisition_root), "--raw-dir", str(raw_root),
                "--cohort-size", str(cohort_size),
                "--seed", str(RUN_CONFIG.get("cohort_seed", 20261228)),
                "--storage-dtype", str(RUN_CONFIG.get("storage_dtype", "float32")),
                "--min-free-gib", str(RUN_CONFIG.get("min_free_gib", 2.0)),
            ]
            if data_source == "attached_cohort_parts":
                acquire_cmd += ["--verify-only"]
                print("Complete cohort attached: re-validating every catalog (no network request)", flush=True)
            else:
                acquire_cmd += [
                    "--workers", str(RUN_CONFIG.get("acquisition_workers", 4)),
                    "--request-interval-s", str(RUN_CONFIG.get("request_interval_s", 0.25)),
                ]
                if max_new:
                    acquire_cmd += ["--max-new", str(max_new)]
                print(
                    "Starting direct TNG50-1 acquisition inside Kaggle: "
                    f"cohort={cohort_size}, seeded={len(seeded)}, "
                    f"max_new={max_new or 'unlimited'}, "
                    f"workers={RUN_CONFIG.get('acquisition_workers', 4)}, "
                    f"pacing={RUN_CONFIG.get('request_interval_s', 0.25)}s, storage={RUN_CONFIG.get('storage_dtype', 'float32')}",
                    flush=True,
                )
            t_acq = time.time()
            try:
                acquisition_proc = subprocess.run(
                    acquire_cmd, cwd=str(repository), env=child_env, check=False
                )
            finally:
                child_env.pop("TNG_API_KEY", None)
                del child_env
            acquisition_elapsed_s = round(time.time() - t_acq, 1)
            manifest_path = acquisition_root / "manifest.json"
            validation_path = acquisition_root / "dataset_validation.json"
            if manifest_path.is_file():
                shutil.copy2(manifest_path, output_dir / "direct_tng_manifest.json")
            if validation_path.is_file():
                shutil.copy2(validation_path, output_dir / "direct_tng_validation.json")
            if (acquisition_root / "dataset_info.json").is_file():
                shutil.copy2(acquisition_root / "dataset_info.json", output_dir / "direct_tng_dataset_info.json")
            partial_session = max_new > 0 and acquisition_proc.returncode == 6
            if acquisition_proc.returncode != 0 and not partial_session:
                raise RuntimeError(
                    "Direct TNG acquisition failed with exit code "
                    f"{acquisition_proc.returncode} after {acquisition_elapsed_s}s; inspect "
                    "direct_tng_manifest.json / direct_tng_validation.json. Training was not started."
                )
            if max_new:
                # acquisition session: persist this session's new galaxies as a part; the
                # control plane publishes them as a private dataset after the kernel ends
                manifest_now = json.loads(manifest_path.read_text(encoding="utf-8"))
                part = write_cohort_part(acquisition_root, manifest_now, seeded,
                                         complete=int(manifest_now.get("acquired", 0)) >= cohort_size)
                report["acquisition_session"] = {
                    "max_new": max_new, "seeded": len(seeded), "parts_attached": (assembled or {}).get("parts", []),
                    "new_galaxies": (part or {}).get("session", {}).get("new_galaxies", 0),
                    "acquired_total": int(manifest_now.get("acquired", 0)), "requested": cohort_size,
                    "cohort_complete": int(manifest_now.get("acquired", 0)) >= cohort_size,
                    "part_file": str(acquisition_root / PART_FILE) if part else None,
                    "part_index": int(RUN_CONFIG.get("acquisition_part_index", len((assembled or {}).get("parts", []))) + 1),
                    "elapsed_s": acquisition_elapsed_s,
                }
                report["status"] = "passed"
                report["acquisition_only"] = True
                _save_report(report, report_path)
                print("\nGEOLIFT_ACQUISITION_SESSION=" + json.dumps(report["acquisition_session"]), flush=True)
                return 0
            direct_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            direct_validation = json.loads(validation_path.read_text(encoding="utf-8"))
            direct_acquisition = {
                "location": str(acquisition_root), "data_source": data_source,
                "cohort_parts": (assembled or {}).get("parts", []),
                "requested": direct_manifest.get("requested"),
                "acquired": direct_manifest.get("acquired"),
                "failed": direct_manifest.get("failed"),
                "candidates_rejected": direct_manifest.get("candidates_rejected"),
                "substitutions": len(direct_manifest.get("substitutions") or []),
                "failure_classes": direct_manifest.get("failure_classes"),
                "workers": direct_manifest.get("acquisition_workers"),
                "storage_dtype": direct_manifest.get("storage_dtype"),
                "storage_bytes": direct_manifest.get("storage_bytes"),
                "genuine_stars_total": sum(int(g.get("n_genuine_stars", 0)) for g in direct_manifest.get("galaxies", {}).values()),
                "wind_phase_excluded_total": sum(int(g.get("n_wind_removed", 0)) for g in direct_manifest.get("galaxies", {}).values()),
                "elapsed_s": acquisition_elapsed_s,
                "validation_passed": direct_validation.get("passed"),
                "validation_problems": direct_validation.get("problems"),
                "genuine_star_filter": direct_validation.get("genuine_star_filter"),
                "content_declaration": direct_validation.get("content_declaration"),
                "secret_name": "TNG_API_KEY",
                "secret_value_logged": False,
            }
            report["direct_tng_acquisition"] = direct_acquisition
            _save_report(report, report_path)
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
        report["pretrain_validation"] = validation
        _save_report(report, report_path)
        tests = {"status": "not_run"}
        if RUN_CONFIG.get("run_tests", True):
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/geolift"], cwd=str(repository),
                                  capture_output=True, text=True)
            tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
            tests = {"status": "passed" if proc.returncode == 0 else "failed", "summary": tail[0],
                     "command": "python -m pytest -q tests/geolift"}
            print(f"\nGEOLIFT_TESTS={json.dumps(tests)}", flush=True)
        train_out = output_dir / "geolift_run"
        # Training budget: the kernel is killed at kernel_run_timeout_seconds. The
        # budget is derived from what is LEFT after acquisition, with a reserve for
        # the held-out evaluation and the final artefact copies; an explicit
        # time_budget_s in the config is an upper bound, never an extension.
        kernel_timeout = float(RUN_CONFIG.get("kernel_run_timeout_seconds", 14400))
        reserve = float(RUN_CONFIG.get("kernel_reserve_s", 1500))
        elapsed = time.time() - T_KERNEL_START
        remaining = kernel_timeout - elapsed - reserve
        configured = RUN_CONFIG.get("time_budget_s")
        if configured is None:
            train_budget = max(600.0, remaining)
        else:
            train_budget = max(60.0, min(float(configured), remaining))
        print(f"Kernel timeout {kernel_timeout:.0f}s, elapsed {elapsed:.0f}s, reserve {reserve:.0f}s -> "
              f"training budget {train_budget:.0f}s (device={device}, variant={variant})", flush=True)
        cmd = [sys.executable, "scripts/experiments/geolift_train.py", "--variant", variant,
               "--out", str(train_out), "--device", device,
               "--time-budget-s", f"{train_budget:.0f}",
               "--n-galaxies", str(RUN_CONFIG.get("n_galaxies", 1500)),
               "--max-particles", str(RUN_CONFIG.get("max_particles", 300000)),
               "--n-views", str(RUN_CONFIG.get("n_views", 3)),
               "--eval-max-galaxies", str(RUN_CONFIG.get("eval_max_galaxies", 0)),
               "--eval-reserve-s", str(RUN_CONFIG.get("eval_reserve_s", 600)),
               "--cache-budget-gib", str(RUN_CONFIG.get("cache_budget_gib", 16.0))]
        if RUN_CONFIG.get("budget_from_throughput", True):
            cmd.append("--budget-from-throughput")
        if RUN_CONFIG.get("resume_drill", True):
            cmd.append("--resume-drill")  # prove the recovery path on the GPU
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
        print("\nGEOLIFT_TRAIN_COMMAND=" + json.dumps(cmd), flush=True)
        t_train = time.time()
        with GpuSampler() as gpu_sampler:
            run_command(cmd, cwd=repository)
        train_wall_s = round(time.time() - t_train, 1)
        gpu_utilization = gpu_sampler.summary()
        print("\nGEOLIFT_GPU_UTILIZATION=" + json.dumps(gpu_utilization), flush=True)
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
        splits = summary.get("splits") or {}
        report["geolift_train"] = {
            "data_tier": summary.get("data_tier"), "attached_kaggle_inputs": attached,
            "pretrain_validation": validation, "resume_checkpoint": str(resume_ckpt) if resume_ckpt else None,
            "grad_nonfinite_skipped": summary.get("grad_nonfinite_skipped"),
            "grad_finite_steps": summary.get("grad_finite_steps"),
            "batches_verified_real": summary.get("batches_verified_real"),
            "loss_curves": summary.get("loss_curves"),
            "splits": {k: {"n": (v or {}).get("n"), "split_sizes": (v or {}).get("split_sizes"),
                           "leak": (v or {}).get("leak")} for k, v in splits.items()},
            "budget_calibration": summary.get("budget_calibration"),
            "training_wall_s_incl_eval": train_wall_s,
            "kernel_train_budget_s": round(train_budget, 1),
            # presence-only probe: is the TNG key attached to the kernel as a Kaggle secret?
            "kaggle_notebook_secret_TNG_API_KEY": kaggle_secret_probe("TNG_API_KEY"),
            "direct_tng_acquisition": direct_acquisition,
            "data_root": root,
            "tests": tests, "steps": summary.get("steps"),
            "epochs_requested": (summary.get("config") or {}).get("epochs"),
            "epochs_done": ((summary.get("loss_curves") or {}).get("epochs_logged")),
            "stopped": summary.get("stopped"), "wall_s": summary.get("wall_s"),
            "gpu": summary.get("gpu"), "gpu_mem_max_mb": summary.get("gpu_mem_max_mb"),
            "params": (summary.get("params") or {}).get("total"),
            "params_per_module": (summary.get("params") or {}).get("per_module"),
            "config": summary.get("config"),
            "best": summary.get("best"), "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "checkpoint_last_sha256": summary.get("checkpoint_last_sha256"),
            "checkpoint_verification": summary.get("checkpoint_verification"),
            "checkpoint_saves": summary.get("checkpoint_saves"),
            "parameter_change": summary.get("parameter_change"),
            "resume_drill": summary.get("resume_drill"),
            "gpu_utilization": gpu_utilization,
            "run_metadata": summary.get("run_metadata"),
            "eval_aggregate": (evaluation.get("aggregate") or summary.get("eval_aggregate")),
            "eval_baselines_and_ablations": evaluation.get("baselines_and_ablations"),
            "eval_n_galaxies": (evaluation.get("aggregate") or {}).get("n_galaxies"),
            "evidence": "GPU-EXECUTED + TRAINED on the declared tier; synthetic_native is NOT real data",
        }
        _save_report(report, report_path)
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
        out = WORKDIR / "galfold-run"
        out.mkdir(parents=True, exist_ok=True)
        (out / "failure.txt").write_text(
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
            encoding="utf-8",
        )
        # keep whatever evidence was collected, marked failed with the cause
        try:
            rp = out / "runtime_report.json"
            rep = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
            rep["status"] = "failed"
            rep["failure"] = f"{type(exc).__name__}: {exc}"[:2000]
            rep["failed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _save_report(rep, rp)
        except Exception:
            pass
        print(f"GALFOLD_KAGGLE_FAILED={type(exc).__name__}: {exc}", flush=True)
        raise
    except SystemExit as exc:
        # a failing child step (pip, acquisition, training) propagates as a non-zero
        # exit code through subprocess.run(check=True): record it like an exception
        if exc.code not in (None, 0):
            out = WORKDIR / "galfold-run"
            out.mkdir(parents=True, exist_ok=True)
            if not (out / "failure.txt").exists():
                (out / "failure.txt").write_text(f"SystemExit: {exc.code}\n", encoding="utf-8")
                print(f"GALFOLD_KAGGLE_FAILED=SystemExit: {exc.code}", flush=True)
        raise
