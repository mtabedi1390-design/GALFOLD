#!/usr/bin/env python3
"""GeoLift-HVAE-PR training CLI (v2).

Examples
--------
    # CPU smoke: synthetic-native population (labelled; not TNG), seconds-minutes
    python scripts/experiments/geolift_train.py --variant smoke --out runs/geolift_smoke

    # GPU training with a wall-clock budget (Kaggle kernel mode)
    python scripts/experiments/geolift_train.py --variant kaggle_gpu --out runs/geolift_gpu \
        --device cuda --time-budget-s 3000 --n-galaxies 2000

    # Real TNG cutouts (canonical HDF5, SFT>0 enforced) when available
    python scripts/experiments/geolift_train.py --variant kaggle_gpu --data-tier cutout --root /data/cutouts

Data tiers (recorded in every artefact):
    synthetic_native  -- physically motivated analytic population sampled at TNG50
                        star-particle resolution (NOT TNG; never reported as real data)
    cutout            -- real TNG50 subhalo cutouts converted to canonical catalogs
    npz               -- the retained 32^3 npz cohort (voxel-surrogate Teacher)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import shutil
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from galfold.geolift.config import GeoLiftConfig, cpu_small, kaggle_gpu, smoke_config  # noqa: E402
from galfold.geolift.data import (GalaxyNpzDataset, RawCutoutDataset, SyntheticNativePopulation,  # noqa: E402
                                   batch_collate, dataset_info)
from galfold.geolift.evaluation import evaluate_dataset  # noqa: E402
from galfold.geolift.model import GeoLiftHVAEPR  # noqa: E402
from galfold.geolift.training import GeoLiftTrainer  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _datasets(args, cfg):
    tier = args.data_tier
    if tier == "npz" or (tier == "auto" and args.root and list(Path(args.root).glob("*.npz"))):
        from galfold.geolift.data import make_dataloaders
        loaders, info = make_dataloaders(args.root, batch_size=cfg.batch_size, seed=cfg.seed)
        return loaders["train"], loaders["validation"], loaders["test"], {"tier": "tng50_npz", **info}
    if tier == "cutout" or (tier == "auto" and args.root and list(Path(args.root).glob("*.hdf5"))):
        root = args.root
        budget = int(getattr(args, "cache_budget_gib", 16.0) * 1024 ** 3)
        mk = lambda split: RawCutoutDataset(root, split=split, target_grid=cfg.target_grid, image_size=cfg.image_size,
                                            seed=cfg.seed, half_extent=cfg.half_extent, cache_budget_bytes=budget)
        return mk("train"), mk("validation"), mk("test"), {"tier": "tng50_raw_cutout", "root": root}
    if tier in ("synthetic", "auto"):
        n = args.n_galaxies or cfg.n_galaxies
        mk = lambda split, part: SyntheticNativePopulation(
            n_galaxies=n, split=split, target_grid=cfg.target_grid, image_size=cfg.image_size,
            n_views=args.n_views, seed=cfg.seed, realisations_per_family=args.realisations_per_family,
            random_cameras=args.random_cameras, return_particles=part, max_particles=args.max_particles)
        info = dataset_info(mk("train", True))
        return mk("train", True), mk("validation", False), mk("test", False), info
    raise SystemExit(f"no data found for tier={tier} root={args.root}")


REPO = Path(__file__).resolve().parents[2]


def dataset_manifest(info, args, train_ds) -> dict:
    """Tier, counts and a content hash of the dataset (manifest file when present)."""
    tier = info.get("tier", info.get("dataset_class"))
    root = Path(args.root) if args.root else None
    manifest_path = root / "manifest.json" if root is not None else None
    files = sorted(p.name for p in root.glob("*.hdf5")) if root is not None and root.is_dir() else []
    digest = hashlib.sha256()
    digest.update(json.dumps({"tier": tier, "files": files}, sort_keys=True).encode())
    if manifest_path is not None and manifest_path.exists():
        digest.update(manifest_path.read_bytes())
    return {"data_tier": tier, "n_train": int(len(train_ds)), "n_files": len(files),
            "manifest_sha256": digest.hexdigest(),
            "manifest_file": str(manifest_path) if manifest_path is not None and manifest_path.exists() else None,
            "real_data": tier == "tng50_raw_cutout"}


def run_metadata() -> dict:
    """Git commit (explicit env or the checkout), software and host facts."""
    commit = os.environ.get("GITHUB_SHA", "").strip() or os.environ.get("GIT_COMMIT", "").strip()
    source = "env" if commit else None
    if not commit:
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                             stderr=subprocess.DEVNULL).strip()
            source = "checkout"
        except Exception:
            commit = None
    return {"git_commit": commit or None, "git_commit_source": source,
            "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node()}


def verify_real_batches(ds, info, n: int = 4) -> dict:
    """Confirm the training set yields real-galaxy batches (tier tag, subhalo ids, particles)."""
    if info.get("tier") != "tng50_raw_cutout":
        return {"checked": 0, "all_real": None, "note": "not the real-data tier"}
    items = [ds[i] for i in range(min(n, len(ds)))]
    ok = all(it.get("data_tier") == "tng50_raw_cutout" and int(it["particles"].n_stars) > 0
             and int(it["subhalo_id"]) > 0 for it in items)
    return {"checked": len(items), "all_real": bool(ok), "subhalo_ids": [int(it["subhalo_id"]) for it in items],
            "genuine_star_counts": [int(it["particles"].n_stars) for it in items]}


def enclosed_fraction_stats(*datasets) -> dict:
    """Enclosed genuine-star mass fraction of the reconstruction domain, per split."""
    out = {}
    for name, ds in zip(("train", "validation", "test"), datasets):
        if ds is None or not hasattr(ds, "half_extent"):
            continue
        # bounded sample (evenly spaced) so the statistic never dominates the runtime budget
        n = len(ds)
        idx = np.unique(np.linspace(0, n - 1, min(n, 64)).astype(int)) if n else []
        fr = []
        for i in idx:
            pb = ds[int(i)].get("particles")  # only particle-bearing tiers carry an enclosed fraction
            if pb is None:
                break
            fr.append(float(pb.meta.get("mass_fraction_in_box", float("nan"))))
        fr = np.array(fr, np.float64)
        if fr.size:
            out[name] = {"n": int(fr.size), "n_split": int(n), "min": float(np.nanmin(fr)), "median": float(np.nanmedian(fr)),
                         "max": float(np.nanmax(fr)), "mean": float(np.nanmean(fr)),
                         "half_extent_kpc": float(ds.half_extent)}
    return out


def loss_curves(events_path: Path, csv_path: Path) -> dict:
    """Per-epoch training/validation loss curves from the event log (machine-readable CSV)."""
    epochs, vals = {}, {}
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "epoch":
                epochs[rec["epoch"]] = rec
            elif rec.get("event") == "validation":
                vals[rec["epoch"]] = rec
    keys = ["nll", "logmass", "kl", "view_rel_mse", "hier_nll", "distill", "conservation_err", "grad_norm"]
    vkeys = ["val_tv", "val_mass_rel_err", "val_view_rel_mse", "val_conservation_err", "val_calibration_ece",
             "val_coverage_1sigma"]
    with csv_path.open("w") as fh:
        fh.write(",".join(["epoch", "stage", "train_loss"] + [f"train_{k}" for k in keys] + vkeys) + "\n")
        for e in sorted(set(epochs) | set(vals)):
            tr, va = epochs.get(e, {}), vals.get(e, {})
            row = [e, tr.get("stage", ""), tr.get("loss", "")]
            row += [tr.get(k, "") for k in keys] + [va.get(k, "") for k in vkeys]
            fh.write(",".join(str(x) for x in row) + "\n")
    return {"csv": csv_path.name, "epochs_logged": len(epochs), "validations_logged": len(vals),
            "final_train_loss": next((epochs[e]["loss"] for e in sorted(epochs, reverse=True)), None),
            "final_val_tv": next((vals[e].get("val_tv") for e in sorted(vals, reverse=True)
                                  if vals[e].get("val_tv") is not None), None)}


def flat_parameters(model) -> torch.Tensor:
    return torch.cat([p.detach().double().flatten().cpu() for p in model.parameters()])


def parameter_change(before: torch.Tensor, model) -> dict:
    """Proof that optimiser updates changed the weights (relative to ``before``)."""
    after = flat_parameters(model)
    delta = after - before
    l2_before = float(before.norm())
    return {"tensors": int(sum(1 for _ in model.parameters())),
            "max_abs_change": float(delta.abs().max()),
            "l2_before": l2_before, "l2_rel_change": float(delta.norm() / max(l2_before, 1e-30)),
            "changed": bool(float(delta.abs().max()) > 0.0)}


def resume_drill(trainer, out: Path) -> dict:
    """Reload the last recovery checkpoint and continue with one optimiser update.

    Proves the recovery path on the training device: weights, optimizer, scheduler,
    scaler, RNG, epoch and step are restored from the file, the next update of the
    plan is taken, and the weights move again. Nothing is saved afterwards: the
    checkpoints keep the state of the finished training.
    """
    path = out / "checkpoint_last.pt"
    if not path.exists():
        return {"performed": False, "reason": "no checkpoint_last.pt"}
    ck = torch.load(path, map_location="cpu", weights_only=False)
    saved_step = int(ck.get("step", -1))
    params_before = flat_parameters(trainer.model)
    step_before = trainer.step
    trainer.load_checkpoint(str(path))
    restored = {"step": trainer.step, "epoch": trainer.epoch, "scheduler_total_steps": trainer.total_steps,
                "optimizer_state_entries": len(trainer.opt.state),
                "scheduler_restored": trainer.sched is not None and bool(trainer.sched.state_dict()),
                "scaler": ("amp_disabled" if not trainer.scaler.is_enabled() else bool(trainer.scaler.state_dict()))}
    ds, cfg = trainer.train_ds, trainer.cfg
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg.seed + trainer.epoch)).tolist()
    start = min(trainer._resume_batch_offset * cfg.batch_size, max(len(order) - 1, 0))
    group = []
    for j in range(max(1, int(getattr(cfg, "grad_accum", 1)))):
        lo = (start + j * cfg.batch_size) % len(order)
        group.append((batch_collate([ds[i] for i in order[lo:][:cfg.batch_size]]), None))
    parts = trainer.run_group(group, trainer.epoch)
    return {"performed": True, "checkpoint_step": saved_step, "step_before_reload": step_before,
            "step_after_update": trainer.step, "update_taken": trainer.step == saved_step + 1,
            "grad_finite": parts.get("grad_finite"), "restored": restored,
            "params_changed_after_reload": parameter_change(params_before, trainer.model)["changed"],
            "optimizer_state_restored": restored["optimizer_state_entries"] > 0}


def verify_checkpoint(model, out: Path) -> dict:
    """Strict reload of the best/last checkpoints; parameter count and hashes."""
    res = {}
    for tag in ("best", "last"):
        p = out / f"checkpoint_{tag}.pt"
        if not p.exists():
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"], strict=True)
            res[tag] = {"loads_strictly": True, "epoch": int(ck.get("epoch", -1)), "step": int(ck.get("step", -1)),
                        "tensors": len(ck["model"]), "state_numel": int(sum(v.numel() for v in ck["model"].values())),
                        "has_optimizer": "optimizer" in ck, "has_scheduler_state": ck.get("scheduler") is not None,
                        "checkpoint_format": ck.get("checkpoint_format"),
                        "sha256": _sha256(p), "bytes": p.stat().st_size}
        except Exception as exc:
            res[tag] = {"loads_strictly": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    return res


def _is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())


def fit_batch_size(trainer, cfg, order, ds, max_fraction: float = 0.80) -> dict:
    """Largest batch <= ``cfg.batch_size`` whose training step fits the accelerator.

    On CUDA the configured batch can exceed the device (measured on the CPU
    under 2-byte autocast: one sample of the production grid-32 profile needs
    several GB). Each candidate is attempted with one genuine teacher-assisted
    step: an out-of-memory attempt is rolled back (no optimiser update has
    happened at that point), the cache is emptied and the batch is halved until
    the step's peak allocation stays below ``max_fraction`` of the device. A
    step that fits is kept as a real training step. Off CUDA nothing is probed.
    """
    rec = {"probed": False, "batch_size_configured": int(cfg.batch_size), "batch_fit_attempts": []}
    if not trainer.use_cuda:
        rec["batch_size_effective"] = int(cfg.batch_size)
        return rec
    total = int(torch.cuda.get_device_properties(trainer.device).total_memory)
    rec.update({"probed": True, "gpu_mem_total_mb": total / 2 ** 20})
    bs = int(cfg.batch_size)
    while True:
        batch = batch_collate([ds[i] for i in order[:bs]])
        torch.cuda.reset_peak_memory_stats()
        attempt = {"batch_size": bs}
        try:
            trainer.train_step(batch, trainer.epoch)
            torch.cuda.synchronize()
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            trainer.opt.zero_grad(set_to_none=True)
            trainer.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            attempt["outcome"] = "oom"
            rec["batch_fit_attempts"].append(attempt)
            if bs == 1:
                raise RuntimeError(
                    f"a batch of 1 does not fit the device ({total / 2 ** 30:.1f} GiB) at this "
                    "model configuration; reduce the reasoner grid or width") from exc
            bs = max(1, bs // 2)
            continue
        peak = int(torch.cuda.max_memory_allocated())
        attempt.update({"outcome": "fits" if peak <= max_fraction * total else "above_fraction",
                        "peak_alloc_mb": peak / 2 ** 20, "fraction_of_device": peak / total})
        rec["batch_fit_attempts"].append(attempt)
        if attempt["outcome"] == "fits":
            break
        if bs == 1:
            break  # keep batch 1 even above the fraction: it ran without error
        bs = max(1, bs // 2)
    rec["batch_size_effective"] = bs
    # keep the configured EFFECTIVE batch: the optimiser step is accumulated from
    # micro-batches of the fitted size, so the optimisation semantics (samples per
    # update, number of updates per epoch, schedule horizon) are those of the profile
    cfg.grad_accum = max(1, math.ceil(rec["batch_size_configured"] / bs))
    cfg.batch_size = bs
    rec["grad_accum"] = int(cfg.grad_accum)
    rec["effective_batch_size"] = int(cfg.grad_accum * bs)
    trainer.steps_per_epoch = optimizer_steps_per_epoch(len(ds), cfg)
    print(f"[geolift] batch fit: configured={rec['batch_size_configured']} effective={bs} "
          f"grad_accum={cfg.grad_accum} (effective batch {rec['effective_batch_size']}) "
          f"gpu_total_mb={rec['gpu_mem_total_mb']:.0f} attempts={rec['batch_fit_attempts']}", flush=True)
    return rec


def optimizer_steps_per_epoch(n_samples: int, cfg) -> int:
    """Optimiser updates per epoch: micro-batches of ``cfg.batch_size`` grouped by ``cfg.grad_accum``."""
    micro = max(1, math.ceil(n_samples / max(1, int(cfg.batch_size))))
    return max(1, math.ceil(micro / max(1, int(getattr(cfg, "grad_accum", 1)))))


def calibrate_budget(trainer, cfg, time_budget_s: float, eval_reserve_s: float, n_steps: int = 8) -> dict:
    """Size the epoch budget from MEASURED throughput instead of assumptions.

    Runs ``n_steps`` genuine optimiser steps on the training split (they are
    the first steps of the run and are kept — nothing is thrown away) plus one
    STUDENT-mode validation pass, derives the per-epoch wall time, and sets
    ``cfg.epochs`` to the largest epoch count that fits into
    ``time_budget_s - eval_reserve_s`` (never above the configured value). The
    one-cycle schedule is then rebuilt for the new total and fast-forwarded to
    the current step so warmup/anneal complete inside the budget.
    """
    import math

    if trainer.train_ds is None or len(trainer.train_ds) == 0:
        return {"skipped": "no training galaxies"}
    cfg_epochs_max = int(cfg.epochs)
    ds = trainer.train_ds
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    fit = fit_batch_size(trainer, cfg, order, ds)
    steps_per_epoch = optimizer_steps_per_epoch(len(ds), cfg)
    accum = int(cfg.grad_accum)
    kept = sum(1 for a in fit["batch_fit_attempts"] if a.get("outcome") in ("fits", "above_fraction"))
    t_step = []
    for k in range(kept, max(kept + 1, min(n_steps, steps_per_epoch))):
        # one optimiser step = accum micro-batches (the same grouping as run_epoch)
        group = []
        for j in range(accum):
            idx = order[((k * accum + j) * cfg.batch_size) % len(order):][:cfg.batch_size]
            group.append((batch_collate([ds[i] for i in idx]), None))
        t0 = time.time()
        trainer.run_group(group, trainer.epoch)
        if trainer.use_cuda:
            torch.cuda.synchronize()
        t_step.append(time.time() - t0)
    steady = t_step[2:] or t_step  # drop the warm-up steps (CUDA context, cuDNN autotune, first HDF5 loads)
    step_s = float(np.median(steady))
    t0 = time.time()
    trainer.validate()
    if trainer.use_cuda:
        torch.cuda.synchronize()
    val_s = time.time() - t0
    epoch_s = steps_per_epoch * step_s + val_s
    usable = float(time_budget_s) - float(eval_reserve_s) - sum(t_step)
    epochs_fit = int(max(1, math.floor(usable / max(epoch_s, 1e-6))))
    epochs_eff = max(1, min(cfg_epochs_max, epochs_fit))
    old_total = trainer.total_steps
    cfg.epochs = epochs_eff
    # keep the curriculum proportional when the budget is smaller than planned
    if epochs_eff < cfg_epochs_max:
        plan = max(1, cfg.teacher_epochs + cfg.distill_epochs)
        cfg.teacher_epochs = max(1, min(cfg.teacher_epochs, int(round(cfg.teacher_epochs * epochs_eff / plan))))
        cfg.distill_epochs = max(0, min(cfg.distill_epochs, epochs_eff - cfg.teacher_epochs))
    if trainer.sched is not None:
        # The calibration steps above were real optimiser steps that already
        # advanced the schedule. The one-cycle horizon must therefore cover
        # those steps PLUS every remaining step of the sized plan, otherwise
        # OneCycleLR raises once the run steps past its total_steps.
        trainer.total_steps = trainer.step + epochs_eff * steps_per_epoch
        trainer.sched = torch.optim.lr_scheduler.OneCycleLR(
            trainer.opt, max_lr=cfg.lr, total_steps=trainer.total_steps, pct_start=0.1)
        for _ in range(trainer.step):
            trainer.sched.step()  # fast-forward to the steps already taken
    trainer._log({"event": "budget_calibration", "steps_measured": len(t_step), "step_wall_s": step_s,
                  "validation_wall_s": val_s, "steps_per_epoch": steps_per_epoch,
                  "estimated_epoch_s": epoch_s, "time_budget_s": time_budget_s,
                  "eval_reserve_s": eval_reserve_s, "epochs_configured": cfg_epochs_max,
                  "epochs_effective": cfg.epochs, "teacher_epochs": cfg.teacher_epochs,
                  "distill_epochs": cfg.distill_epochs, "one_cycle_total_steps": trainer.total_steps,
                  "one_cycle_total_steps_before": old_total,
                  "batch_size_configured": fit["batch_size_configured"],
                  "batch_size_effective": fit["batch_size_effective"],
                  "grad_accum": fit.get("grad_accum", 1), "effective_batch_size": fit.get("effective_batch_size"),
                  "batch_fit_attempts": fit["batch_fit_attempts"],
                  "gpu_mem_total_mb": fit.get("gpu_mem_total_mb"),
                  "gpu_mem_max_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if trainer.use_cuda else 0.0})
    return {"steps_measured": len(t_step), "step_wall_s_median": step_s, "step_wall_s_all": t_step,
            "validation_wall_s": val_s, "steps_per_epoch": steps_per_epoch, "estimated_epoch_s": epoch_s,
            "epochs_configured": cfg_epochs_max, "epochs_effective": int(cfg.epochs),
            "teacher_epochs": int(cfg.teacher_epochs), "distill_epochs": int(cfg.distill_epochs),
            "time_budget_s": time_budget_s, "eval_reserve_s": eval_reserve_s,
            "one_cycle_total_steps": trainer.total_steps,
            "batch_size_configured": fit["batch_size_configured"],
            "batch_size_effective": fit["batch_size_effective"],
            "grad_accum": fit.get("grad_accum", 1), "effective_batch_size": fit.get("effective_batch_size"),
            "batch_fit_attempts": fit["batch_fit_attempts"],
            "gpu_mem_total_mb": fit.get("gpu_mem_total_mb"),
            "gpu_mem_max_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if trainer.use_cuda else 0.0,
            "samples_per_s_estimate": cfg.batch_size / max(step_s, 1e-9)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=["smoke", "cpu_small", "kaggle_gpu"], default="smoke")
    ap.add_argument("--data-tier", choices=["auto", "synthetic", "cutout", "npz"], default="auto")
    ap.add_argument("--root", default=None)
    ap.add_argument("--half-extent", type=float, default=None,
                    help="cubic half-extent (kpc) of the reconstruction domain; default: config")
    ap.add_argument("--out", default="runs/geolift")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-galaxies", type=int, default=None)
    ap.add_argument("--n-views", type=int, default=3)
    ap.add_argument("--random-cameras", action="store_true")
    ap.add_argument("--realisations-per-family", type=int, default=3)
    ap.add_argument("--max-particles", type=int, default=400_000)
    ap.add_argument("--time-budget-s", type=float, default=None, help="stop training after this wall time")
    ap.add_argument("--budget-from-throughput", action="store_true",
                    help="measure step/validation throughput first and size epochs (and the LR schedule) "
                         "so the configured curriculum completes inside --time-budget-s")
    ap.add_argument("--eval-reserve-s", type=float, default=600.0,
                    help="wall time reserved for the held-out evaluation when sizing the epoch budget")
    ap.add_argument("--cache-budget-gib", type=float, default=16.0,
                    help="RAM budget of the in-domain particle cache (real-data tier); fails closed above it")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grid", type=int, default=None, help="override reasoner grid")
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--target-grid", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from", default=None,
                    help="checkpoint path to resume from (e.g. a prior run's geolift_checkpoint_last.pt "
                         "attached as a Kaggle input); copied into --out and continued")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--resume-drill", action="store_true",
                    help="after training: reload the last checkpoint (weights, optimizer, scheduler, RNG, step) "
                         "and run one more optimiser update from it, proving the recovery path on this device")
    ap.add_argument("--eval-max-galaxies", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = {"smoke": smoke_config, "cpu_small": cpu_small, "kaggle_gpu": kaggle_gpu}[args.variant]()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.half_extent is not None:
        cfg.half_extent = float(args.half_extent)
    for key in ("grid", "image_size", "target_grid", "width", "batch_size", "lr"):
        val = getattr(args, key)
        if val is not None:
            setattr(cfg, key, val)
    if cfg.image_size is None:
        cfg.image_size = cfg.target_grid
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg.device = device
    if device == "cpu":
        cfg.amp = False
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_ds, val_ds, test_ds, info = _datasets(args, cfg)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": args.n_views})
    # recompute reasoner/decoder intermediates in backward (same function and gradients)
    model.activation_checkpointing = bool(getattr(cfg, "activation_checkpointing", False))
    model.reasoner.checkpoint_blocks = model.activation_checkpointing
    if args.random_cameras:
        model.image_half_extent = cfg.half_extent * float(np.sqrt(3.0))
    model = model.to(device)
    trainer = GeoLiftTrainer(model, cfg, str(out), device=device, train_ds=train_ds, val_ds=val_ds)
    trainer.dataset_manifest = dataset_manifest(info, args, train_ds)
    trainer.run_metadata = run_metadata()
    resume_path = args.resume_from or ((out / "checkpoint_last.pt") if args.resume and (out / "checkpoint_last.pt").exists() else None)
    resumed_plan = None
    if resume_path and Path(resume_path).exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        prior = (ck.get("dataset_manifest") or {}).get("manifest_sha256")
        if prior and prior != trainer.dataset_manifest["manifest_sha256"]:
            raise SystemExit(f"refusing to resume: checkpoint dataset manifest {prior[:12]} != current "
                             f"{trainer.dataset_manifest['manifest_sha256'][:12]} (different data)")
        if str(Path(resume_path).resolve()) != str((out / "checkpoint_last.pt").resolve()):
            shutil.copyfile(resume_path, out / "checkpoint_last.pt")
        prior_events = Path(resume_path).with_name("geolift_events.jsonl")
        if prior_events.exists() and not (out / "events.jsonl").exists():
            shutil.copyfile(prior_events, out / "events.jsonl")  # history continues (append)
        trainer.load_checkpoint(str(out / "checkpoint_last.pt"))
        trainer.resume_from = str(resume_path)
        # The training plan (epoch count, curriculum split) was sized by the FIRST
        # session's throughput calibration and the one-cycle LR schedule in the
        # checkpoint was built for it. A resumed session continues that exact plan
        # (optimizer, scheduler and RNG state are restored above); it never
        # re-calibrates, which would rebuild the schedule with a shorter horizon.
        plan = ck.get("config") or {}
        for key in ("epochs", "teacher_epochs", "distill_epochs", "batch_size", "grad_accum"):
            if key in plan:
                setattr(cfg, key, int(plan[key]))  # the fitted micro-batch and its accumulation too
        trainer.steps_per_epoch = optimizer_steps_per_epoch(len(train_ds), cfg)
        resumed_plan = {"resumed": True, "resumed_from": str(resume_path), "resumed_step": int(trainer.step),
                        "resumed_epoch": int(trainer.epoch), "resumed_mid_epoch_at_batch": int(trainer._resume_batch_offset),
                        "planned_epochs": int(cfg.epochs), "planned_teacher_epochs": int(cfg.teacher_epochs),
                        "planned_distill_epochs": int(cfg.distill_epochs), "one_cycle_total_steps": int(trainer.total_steps)}
        print(f"[geolift] resume: step={trainer.step} epoch={trainer.epoch} mid_epoch_batch={trainer._resume_batch_offset} "
              f"planned_epochs={cfg.epochs} total_steps={trainer.total_steps}", flush=True)
    print(f"[geolift] device={device} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} "
          f"params={model.parameter_count()['total']} data={info.get('tier', info.get('dataset_class'))} "
          f"n_train={len(train_ds)} n_val={len(val_ds)} n_test={len(test_ds)}", flush=True)
    split_report = {"train": dataset_info(train_ds), "validation": dataset_info(val_ds) if val_ds is not None else None,
                    "test": dataset_info(test_ds) if test_ds is not None else None}
    params_before_training = flat_parameters(model)
    calibration = resumed_plan
    train_budget = args.time_budget_s
    if args.budget_from_throughput and args.time_budget_s and resumed_plan is None:
        t_cal = time.time()
        calibration = calibrate_budget(trainer, cfg, args.time_budget_s, args.eval_reserve_s)
        print("[geolift] budget calibration: " + json.dumps({k: v for k, v in calibration.items()
                                                             if k != "step_wall_s_all"}, default=float), flush=True)
        # the calibration steps are real training steps: their wall time is part of the budget
        train_budget = max(60.0, args.time_budget_s - (time.time() - t_cal))
    res = trainer.train(epochs=cfg.epochs, time_budget_s=train_budget, max_steps=args.max_steps)
    # training counts are fixed here: the resume drill below takes one extra update on purpose
    train_counts = {"steps": res["steps"], "grad_finite_steps": trainer.grad_finite_steps,
                    "grad_nonfinite_skipped": trainer.grad_nonfinite_skipped, "checkpoint_saves": trainer.checkpoint_saves}
    curves = loss_curves(out / "events.jsonl", out / "loss_curves.csv")
    ckpt_verify = verify_checkpoint(model, out)
    drill = resume_drill(trainer, out) if args.resume_drill else {"performed": False, "reason": "not requested"}
    param_change = parameter_change(params_before_training, model)
    info_full = {**info, "enclosed_mass_fraction": enclosed_fraction_stats(train_ds, val_ds, test_ds)}
    summary = {"variant": args.variant, "device": device, "data": info_full, "config": cfg.__dict__,
               "params": model.parameter_count(), "steps": res["steps"], "best": res["best"],
               "stopped": res["stopped"], "wall_s": time.time() - t0,
               "torch": torch.__version__, "cuda": torch.cuda.is_available(),
               "cuda_version": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "gpu_mem_max_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0,
               "python": platform.python_version(), "numpy": np.__version__,
               "data_tier": info.get("tier", info.get("dataset_class")),
               "dataset_manifest": trainer.dataset_manifest, "run_metadata": trainer.run_metadata,
               "resume_from": trainer.resume_from, "checkpoint_saves": train_counts["checkpoint_saves"],
               "grad_finite_steps": train_counts["grad_finite_steps"], "grad_nonfinite_skipped": train_counts["grad_nonfinite_skipped"],
               "loss_curves": curves, "checkpoint_verification": ckpt_verify,
               "parameter_change": param_change, "resume_drill": drill,
               "checkpoint_sha256": _sha256(out / "checkpoint_best.pt") if (out / "checkpoint_best.pt").exists() else None,
               "checkpoint_last_sha256": _sha256(out / "checkpoint_last.pt") if (out / "checkpoint_last.pt").exists() else None,
               "batches_verified_real": verify_real_batches(train_ds, info),
               "splits": split_report, "budget_calibration": calibration,
               "split_leakage": {name: (rep or {}).get("leak") for name, rep in split_report.items()}}
    if not args.no_eval:
        trainer.load_checkpoint(str(out / "checkpoint_best.pt" if (out / "checkpoint_best.pt").exists() else out / "checkpoint_last.pt"), tag_resume=False)
        from galfold.geolift.data import batch_collate
        loader = torch.utils.data.DataLoader(test_ds, batch_size=cfg.batch_size, collate_fn=batch_collate)
        # population-mean baseline: normalised mean of (up to 64) TRAINING volumes only
        train_volumes = None
        if hasattr(train_ds, "galaxy") and len(train_ds) > 0:
            idx = np.unique(np.linspace(0, len(train_ds) - 1, min(64, len(train_ds))).astype(int))
            train_volumes = torch.stack([torch.from_numpy(train_ds.galaxy(int(train_ds.split_indices[i]))["volume"])
                                         for i in idx])
        ev = evaluate_dataset(model, loader, device=device, half_extent=cfg.half_extent,
                              max_galaxies=args.eval_max_galaxies or 0,
                              with_ablation=True, train_volumes=train_volumes)
        ev["dataset_info"] = dataset_info(test_ds); ev["data_tier"] = summary["data_tier"]
        ev["evidence"] = "STUDENT-mode held-out evaluation on the declared data tier (synthetic_native is NOT real data)"
        (out / "eval_test.json").write_text(json.dumps(ev, indent=1, default=float))
        summary["eval_aggregate"] = ev["aggregate"]; summary["eval_baselines_and_ablations"] = ev.get("baselines_and_ablations")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary.get(k) for k in ("steps", "best", "stopped", "wall_s", "eval_aggregate")}, default=float), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
