"""GCBP-U training entry point on real DR2 + TNG50 PartType4 data.

This is the single training entry point. It trains the existing GCBP-U model on
the compact cohort cache produced by ``scripts/data/build_cohort_cache.py``, and
it keeps the physical contracts explicit:

* 2D inputs are SKIRT broadband **intensity** in MJy/sr, in fixed band order with
  an explicit band-availability plane. They are never treated as mass.
* The 3D target is intrinsic stellar mass from PartType4, in the 1e10 Msun/h
  code unit, voxelised at 32^3.
* The projection term compares a **mass** projection of the predicted volume
  against the **mass** projection of the same PartType4 volume through the same
  camera, at the same 32x32 resolution. Intensity never enters a loss.
* Camera frames are simulation-oracle geometry: they are reconstructed from
  PartType4 masses, coordinates and velocities, and exist only because the
  simulation provides the particles. They are **not** available for real
  observations, so nothing here supports inference on real images.

Selection, stopping and checkpointing are validation-based; the test split is
touched once, after model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from galfold.gcbpu import (  # noqa: E402
    CameraView,
    GCBPUConfig,
    GCBPUModel,
    gcbp_objective,
    split_uncertainty,
)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_cohort(manifest_path: Path, cache_dir: Path, verify_digest: bool = True) -> Dict[str, Dict]:
    """Load every cached galaxy named in the cohort manifest.

    The manifest is written twice in a cohort's life: once per acquisition shard
    (with ``cache.path``) and once by the merge audit (with ``cache_sha256`` and
    the cache file named after the subhalo). Both shapes are accepted, and the
    recorded digest is checked when present, so a cache swapped underneath the
    run cannot silently train the model.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    galaxies: Dict[str, Dict] = {}
    for entry in manifest["galaxies"]:
        sid = str(entry["subhalo_id"])
        candidates: List[str] = []
        cached = entry.get("cache")
        if isinstance(cached, dict) and cached.get("path"):
            candidates.append(cached["path"])
        if entry.get("cache_path"):
            candidates.append(entry["cache_path"])
        candidates.append(f"{sid}.npz")
        path = next((Path(cache_dir) / name for name in candidates if (Path(cache_dir) / name).exists()), None)
        if path is None:
            continue
        expected = entry.get("cache_sha256") or (cached or {}).get("sha256")
        if verify_digest and expected and len(str(expected)) == 64:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                raise SystemExit(f"cache digest mismatch for subhalo {sid}: {path}")
        with np.load(path) as data:
            payload = {
                "images": data["images"].astype(np.float32),
                "band_mask": data["band_mask"].astype(np.float32),
                "volume": data["volume"].astype(np.float64),
                "mass_proj": data["mass_proj"].astype(np.float32),
                "rotation": data["rotation"].astype(np.float64),
                "total_mass": float(data["total_mass"]),
            }
        payload["split"] = entry.get("split")
        payload["meta"] = entry
        galaxies[sid] = payload
    return galaxies


def resolve_channel_metadata(manifest_doc: Dict, galaxies: Dict[str, Dict]):
    """Band and view lists, whether recorded per galaxy or once at the top level.

    Acquisition shards record ``bands``/``views`` inside each galaxy entry; the
    merge audit records them once for the cohort. Both are legitimate shapes.
    """
    first = next(iter(galaxies.values()))["meta"]
    bands = manifest_doc.get("bands") or first.get("bands")
    views = manifest_doc.get("views") or first.get("views") or ["FO", "EO"]
    if not bands:
        raise SystemExit("cohort manifest records no band list; refusing to guess channel order")
    return list(bands), list(views)


def to_tensors(example: Dict, config: GCBPUConfig) -> Dict[str, object]:
    """Assemble one system: fixed band channels + mask plane, cameras, targets."""
    images = example["images"]                      # (V, C, S, S)
    masks = example["band_mask"]                    # (V, C)
    views, channels = images.shape[0], images.shape[1]
    size = images.shape[-1]

    # Each band channel is followed by its own availability plane, so a missing
    # band is a stated fact rather than an unexplained zero.
    mask_plane = masks.reshape(views, channels, 1, 1) * np.ones(
        (views, channels, size, size), dtype=np.float32
    )
    model_images = np.concatenate([images, mask_plane], axis=1)   # (V, C+1, S, S)

    volume = torch.tensor(example["volume"], dtype=torch.float32)
    prob = volume / volume.sum()
    total_mass = float(example["total_mass"])
    cameras = [
        CameraView(
            rotation=tuple(tuple(float(x) for x in row) for row in example["rotation"][index]),
            fov=1.0,
            image_size=size,
        )
        for index in range(views)
    ]
    view_present = [bool(masks[index].any()) for index in range(views)]
    return {
        "images": torch.tensor(model_images, dtype=torch.float32)[None],   # (1, V, C+1, S, S)
        "cameras": cameras,
        "available": torch.tensor([view_present]),
        "target_prob": prob.reshape(1, 1, *prob.shape),
        "target_log_mass": torch.tensor([math.log10(total_mass)], dtype=torch.float32),
        "observed_mass_proj": torch.tensor(example["mass_proj"], dtype=torch.float32),  # (V, S, S)
        "total_mass": total_mass,
        "volume": volume,
        "split": example.get("split"),
    }


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def sigma_from_log(log_sigma: float) -> float:
    """Convert the model's predicted log standard deviation into dex.

    ``split_uncertainty`` returns the raw ``log_sigma`` block and
    ``mass_log_normal_nll`` exponentiates it, so any comparison against an error
    must exponentiate too. Treating log sigma as sigma silently reports a
    negative uncertainty and a meaningless coverage figure.
    """
    return float(math.exp(float(log_sigma)))


def _projection_correlation(model_prob: torch.Tensor, observed_mass_proj: torch.Tensor, cameras) -> List[float]:
    """Correlation between the model's mass projection and the PartType4 mass projection.

    This is mass against mass. It is a reconstruction diagnostic, not evidence of
    uniqueness: many 3D configurations project identically.
    """
    from galfold.gcbpu import project_mass

    volume = model_prob.double()          # unit-sum probability volume
    correlations = []
    for index, camera in enumerate(cameras):
        projected = project_mass(volume, camera)["image"].reshape(-1).cpu().numpy()
        observed = observed_mass_proj[index].reshape(-1).cpu().numpy()
        if projected.std() > 0 and observed.std() > 0:
            correlations.append(float(np.corrcoef(projected, observed)[0, 1]))
    return correlations


def evaluate(model, tensors: Dict[str, Dict], ids: List[str], config, baseline_log_mass: float,
             shuffle_images: bool = False) -> Dict:
    """Per-galaxy and aggregate evaluation on a galaxy-level split."""
    if not ids:
        return {"n_systems": 0}
    model.eval()
    rows = []
    order = list(ids)
    with torch.no_grad():
        for position, sid in enumerate(order):
            batch = tensors[sid]
            images = batch["images"]
            if shuffle_images:
                other = tensors[order[(position + 1) % len(order)]]["images"]
                images = other
            outputs = model(images, batch["cameras"], available=batch["available"])
            predicted = float(10.0 ** outputs["log_mass"][0])
            truth = batch["total_mass"]
            log_sigma_value = None
            sigma = None
            if "log_sigma" in outputs:
                log_sigma_value = float(split_uncertainty(outputs["log_sigma"], config.radial_bins)["total_mass"][0])
                sigma = sigma_from_log(log_sigma_value)
            prob = outputs["prob"]
            vol_pred = prob.detach() * predicted
            correlations = _projection_correlation(prob, batch["observed_mass_proj"], batch["cameras"])
            target_prob = batch["target_prob"]
            rows.append({
                "subhalo_id": int(sid),
                "split": tensors[sid]["split"],
                "true_mass_code": truth,
                "predicted_mass_code": predicted,
                "abs_log10_mass_error": abs(math.log10(predicted) - math.log10(truth)),
                "signed_log10_mass_error": math.log10(predicted) - math.log10(truth),
                "predicted_total_mass_error_fraction": (predicted - truth) / truth,
                "mass_conservation": float(vol_pred.sum() / max(predicted, 1e-30)),
                "shape_tv": float(torch.abs(prob - target_prob).sum() / 2.0),
                "projection_correlation": float(np.mean(correlations)) if correlations else None,
                "sigma_log10_mass_dex": sigma,
                "log_sigma_total_mass": log_sigma_value,
                "within_1sigma": (abs(math.log10(predicted) - math.log10(truth)) <= sigma) if sigma else None,
                "finite": bool(torch.isfinite(outputs["prob"]).all() and torch.isfinite(outputs["log_mass"]).all()),
            })

    errors = [row["abs_log10_mass_error"] for row in rows]
    baseline_errors = [abs(math.log10(row["true_mass_code"]) - baseline_log_mass) for row in rows]
    correlations = [row["projection_correlation"] for row in rows if row["projection_correlation"] is not None]
    sigmas = [row for row in rows if row["sigma_log10_mass_dex"]]
    aggregate = {
        "n_systems": len(rows),
        "mean_abs_log10_mass_error": float(np.mean(errors)),
        "median_abs_log10_mass_error": float(np.median(errors)),
        "max_abs_log10_mass_error": float(np.max(errors)),
        "mean_shape_tv": float(np.mean([row["shape_tv"] for row in rows])),
        "mean_projection_correlation": float(np.mean(correlations)) if correlations else None,
        "constant_baseline_median_abs_log10_mass_error": float(np.median(baseline_errors)),
        "beats_constant_baseline": bool(np.median(errors) < np.median(baseline_errors)),
        "mean_sigma_log10_mass_dex": float(np.mean([row["sigma_log10_mass_dex"] for row in sigmas])) if sigmas else None,
        "coverage_within_1sigma": float(np.mean([1.0 if row["within_1sigma"] else 0.0 for row in sigmas])) if sigmas else None,
        "all_finite": bool(all(row["finite"] for row in rows)),
        "mass_conservation_max_deviation": float(np.max([abs(row["mass_conservation"] - 1.0) for row in rows])),
    }
    return {"aggregate": aggregate, "per_galaxy": rows}


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _rng_state() -> Dict:
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng(state: Dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO, text=True).strip()
    except Exception:  # noqa: BLE001
        return os.environ.get("GITHUB_SHA", "unknown")


def train(args) -> int:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    use_cuda = torch.cuda.is_available() and not args.force_cpu
    device = torch.device("cuda" if use_cuda else "cpu")
    precision = "amp_fp16" if use_cuda else "fp32_cpu"
    hardware = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "precision_mode": precision,
        "cuda_bf16_supported": bool(use_cuda and torch.cuda.is_bf16_supported()),
    }
    print(f"hardware: {hardware}")
    if not use_cuda:
        print("NOTE: no CUDA device; this run is CPU fp32 and must not be reported as a GPU run.")

    galaxies = load_cohort(args.cohort_manifest, args.cache_dir)
    if not galaxies:
        print("no cached galaxies found", file=sys.stderr)
        return 3
    tensors = {sid: to_tensors(example, GCBPUConfig(out_vox=args.vox, image_size=args.image_size,
                                                   image_channels=example["images"].shape[1] + 1))
               for sid, example in galaxies.items()}
    splits = {"train": [], "validation": [], "test": []}
    for sid, example in galaxies.items():
        split = example.get("split")
        if split in splits:
            splits[split].append(sid)
    for name in splits:
        splits[name].sort()
    if not splits["train"]:
        print("no training galaxies", file=sys.stderr)
        return 3

    manifest_doc = json.loads(Path(args.cohort_manifest).read_text())
    channel_metadata = resolve_channel_metadata(manifest_doc, galaxies)
    n_bands = galaxies[next(iter(galaxies))]["images"].shape[1]
    config = GCBPUConfig(
        out_vox=args.vox,
        image_size=args.image_size,
        image_channels=2 * n_bands,      # band channels plus their availability planes
        lambda_mass=args.lambda_mass,
        lambda_proj=args.lambda_proj,
    ).validate()
    model = GCBPUModel(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    start_epoch, best_val, best_state, bad_epochs, global_step = 0, float("inf"), None, 0, 0

    if args.resume and Path(args.resume).exists():
        # Checkpoints are written by this script and contain numpy RNG state, so
        # weights_only must be off; the file is our own artifact, not a download.
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        _restore_rng(checkpoint["rng"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val_loss", float("inf"))
        best_state = checkpoint.get("best_state")
        bad_epochs = checkpoint.get("epochs_without_improvement", 0)
        global_step = checkpoint.get("global_step", 0)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    baseline_log_mass = float(np.mean([math.log10(tensors[sid]["total_mass"]) for sid in splits["train"]]))
    history: List[Dict] = []
    started = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_losses = {"total": [], "shape": [], "mass": [], "projection": []}
        order = splits["train"][:]
        random.shuffle(order)
        for sid in order:
            batch = tensors[sid]
            images = batch["images"].to(device)
            # projection_loss wants (B, H, W) mass images: add the batch axis.
            observed = [batch["observed_mass_proj"][i].unsqueeze(0).to(device)
                        for i in range(batch["observed_mass_proj"].shape[0])]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_cuda):
                outputs = model(images, batch["cameras"], available=batch["available"].to(device))
                losses = gcbp_objective(
                    outputs,
                    target_prob=batch["target_prob"].to(device),
                    target_log_mass=batch["target_log_mass"].to(device),
                    # Mass-against-mass under matching cameras and resolution.
                    observed_mass_images=observed,
                    cameras=batch["cameras"],
                    config=config,
                )
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            for key in epoch_losses:
                if key in losses:
                    epoch_losses[key].append(float(losses[key]))

        scheduler.step()
        validation = evaluate(model, tensors, splits["validation"] or splits["train"], config, baseline_log_mass)
        val_loss = validation["aggregate"]["mean_shape_tv"]
        improved = val_loss < best_val - 1e-6
        if improved:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        record = {
            "epoch": epoch,
            "step": global_step,
            "train_loss_mean": float(np.mean(epoch_losses["total"])) if epoch_losses["total"] else None,
            "train_shape_mean": float(np.mean(epoch_losses["shape"])) if epoch_losses["shape"] else None,
            "train_mass_mean": float(np.mean(epoch_losses["mass"])) if epoch_losses["mass"] else None,
            "train_projection_mean": float(np.mean(epoch_losses["projection"])) if epoch_losses["projection"] else None,
            "val_shape_tv": val_loss,
            "val_median_mass_error": validation["aggregate"]["median_abs_log10_mass_error"],
            "val_beats_baseline": validation["aggregate"]["beats_constant_baseline"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(f"epoch {epoch:3d} loss={record['train_loss_mean']:.4f} "
              f"proj={record['train_projection_mean']} val_tv={val_loss:.4f} "
              f"val_mass_err={record['val_median_mass_error']:.3f}")
        if bad_epochs >= args.patience:
            print(f"early stopping at epoch {epoch} after {bad_epochs} epochs without improvement")
            break

    duration = time.time() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    test_eval = evaluate(model, tensors, splits["test"], config, baseline_log_mass)
    val_eval = evaluate(model, tensors, splits["validation"], config, baseline_log_mass)
    shuffled = evaluate(model, tensors, splits["test"], config, baseline_log_mass, shuffle_images=True)
    train_eval = evaluate(model, tensors, splits["train"], config, baseline_log_mass)

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out / "gcbpu_checkpoint.pt"
    manifest_hash = hashlib.sha256(Path(args.cohort_manifest).read_bytes()).hexdigest()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": len(history) - 1 if history else 0,
            "global_step": global_step,
            "best_val_loss": best_val,
            "epochs_without_improvement": bad_epochs,
            "best_state": best_state,
            "config": config.to_dict(),
            "rng": _rng_state(),
            "git_commit": _git_commit(),
            "cohort_ids": sorted(galaxies),
            "split_ids": splits,
            "manifest_sha256": manifest_hash,
            "seed": args.seed,
            "hardware": hardware,
        },
        checkpoint_path,
    )
    checkpoint_bytes = checkpoint_path.stat().st_size
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    # Clean reload pass: a fresh model built from the saved config must reproduce
    # the recorded test metrics and produce finite, physical outputs.
    reload_model = GCBPUModel(GCBPUConfig(**{k: v for k, v in config.to_dict().items()})).to(device)
    reload_model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=False)["model"]
    )
    reload_eval = evaluate(reload_model, tensors, splits["test"], config, baseline_log_mass)
    reload_agrees = (
        reload_eval["aggregate"]["n_systems"] == test_eval["aggregate"]["n_systems"]
        and abs(reload_eval["aggregate"]["median_abs_log10_mass_error"]
                - test_eval["aggregate"]["median_abs_log10_mass_error"]) < 1e-6
        and reload_eval["aggregate"]["all_finite"]
    )

    record = {
        "schema": "galfold.gcbpu_training_record/v1",
        "git_commit": _git_commit(),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "workflow": os.environ.get("GITHUB_WORKFLOW"),
        "hardware": hardware,
        "seed": args.seed,
        "config": config.to_dict(),
        "cohort": {
            "n_galaxies": len(galaxies),
            "galaxy_ids": sorted(galaxies),
            "splits": splits,
            "manifest_sha256": manifest_hash,
            "bands": channel_metadata[0],
            "views": channel_metadata[1],
            "label": os.environ.get("COHORT_LABEL", f"n{len(galaxies)}"),
        },
        "training": {
            "epochs_completed": len(history),
            "optimizer_steps": global_step,
            "duration_seconds": round(duration, 2),
            "learning_rate": args.lr,
            "batch_policy": "one system per step (galaxy-level)",
            "patience": args.patience,
            "loss_contract": {
                "shape": "TV/2 between unit-sum mass distributions",
                "mass": "log-normal NLL on log10 total stellar mass",
                "projection": "mass projection vs PartType4 mass projection, matched camera and 32x32 resolution",
                "intensity_in_any_loss": False,
            },
            "history": history,
        },
        "selection": {
            "metric": "validation shape TV (lower is better)",
            "best_val_loss": best_val,
            "best_epoch": int(np.argmin([h["val_shape_tv"] for h in history])) if history else None,
        },
        "evaluation": {
            "train": train_eval,
            "validation": val_eval,
            "test": test_eval,
            "test_shuffled_control": shuffled,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "bytes": checkpoint_bytes,
            "sha256": checkpoint_sha,
            "reload_verified": bool(reload_agrees),
            "reload_median_mass_error": reload_eval["aggregate"]["median_abs_log10_mass_error"],
        },
        "camera_geometry": (
            "Simulation-oracle: reconstructed from PartType4 masses, coordinates and "
            "velocities. Not available for real observations; no inference on real "
            "images is claimed or possible."
        ),
        "limitations": [
            f"Single seed ({args.seed}) and a small galaxy-level cohort; no population claim.",
            "3D reconstruction is not unique: many volumes share a projection.",
            "Images are synthetic SKIRT renders, not real observational data.",
            "Projection correlations are reconstruction diagnostics, not calibrated photometry.",
        ],
    }
    (args.out / "training_record.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    print(f"checkpoint {checkpoint_path} ({checkpoint_bytes} bytes) sha256={checkpoint_sha}")
    print(f"reload verified: {reload_agrees}")
    print("test aggregate:", json.dumps(test_eval["aggregate"], indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train GCBP-U on real DR2 + PartType4 data")
    parser.add_argument("--cohort-manifest", type=Path, default=Path("cohort/cohort_manifest.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cohort"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambda-mass", dest="lambda_mass", type=float, default=1.0)
    parser.add_argument("--lambda-proj", dest="lambda_proj", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--vox", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
