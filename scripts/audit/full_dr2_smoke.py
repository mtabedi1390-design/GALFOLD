#!/usr/bin/env python
"""Full-DR2 128^3 hardware measurement and authorised smoke training.

Two jobs in one reproducible run, both on **real** tensors:

**Measurement (no update).** Forward and backward on a real 128^3 batch, recording device,
precision, peak memory, step time, gradient coverage and the parameter checksum before/after.
This answers "does the 128^3 model fit and run" with a number, not an assumption.

**Smoke training (20 updates, authorised by Mission 7).** Two genuine Train-partition
galaxies, ``max_updates = 20``, checkpoint written every 10 updates and at the end. The
checkpoint is reloaded into a fresh model, the parameter checksums are compared, the
provenance is checked against the live dataset, and a 64^3 checkpoint is offered to the
128^3 model to prove the contract guard refuses it.

Nothing here touches the test partition: the batcher refuses it and the only partitions
requested are ``train`` and ``val``.

Usage::

    python scripts/audit/full_dr2_smoke.py --dataset /tmp/full_dr2_128_tensors \\
        --out docs/evidence/full_dr2_128 --authorize-optimizer-steps
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold import full_dr2 as FD  # noqa: E402
from galfold.canonical_training import (  # noqa: E402
    AuthorizationError,
    BandSumBaseline,
    CanonicalBatcher,
    CheckpointMismatch,
    ConstantMassBaseline,
    Trainer,
    TrainConfig,
    build_provenance,
    load_checkpoint,
    model_config_for,
    model_parameter_checksum,
)
from galfold.gcbpu import GCBPUModel  # noqa: E402

SCHEMA = "galfold.full_dr2.smoke/v1"


# --------------------------------------------------------------------- utilities
def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(usage / 1024.0, 1)          # Linux reports kilobytes


def hardware_report(device: str) -> Dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda_available": cuda,
        "cuda_device_count": torch.cuda.device_count() if cuda else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
        "requested_device": device,
        "resolved_device": device,
        "gpu_used": cuda and device != "cpu",
        "silent_cpu_fallback": False,
        "note": ("no GPU was available to this runner; the CPU path is explicit and every "
                 "measurement below is a CPU measurement" if not cuda else ""),
    }


def measure_batch(trainer: Trainer, batch_size: int, partition: str = "train",
                  limit: Optional[int] = None) -> Dict[str, Any]:
    """Forward + backward on one real batch, timed, with no optimizer update."""
    model = trainer.model
    before = model_parameter_checksum(model)
    batcher = CanonicalBatcher(trainer.dataset, trainer.model_config, batch_size,
                               partition=partition, seed=trainer.train_config.seed, epoch=0,
                               limit=limit)
    started = time.perf_counter()
    batch = trainer.to_device(next(iter(batcher.batches())))
    load_seconds = time.perf_counter() - started

    if trainer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    forward_started = time.perf_counter()
    from galfold.canonical_training import v1_objective
    outputs = model(batch.images, batch.cameras, batch.available)
    losses = v1_objective(outputs, batch, trainer.model_config)
    losses["total"].backward()
    step_seconds = time.perf_counter() - forward_started
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    grad_norm = float(torch.sqrt(sum(torch.sum(g ** 2) for g in grads))) if grads else 0.0
    after = model_parameter_checksum(model)
    trainer.optimizer.zero_grad(set_to_none=True)
    peak_cuda = (torch.cuda.max_memory_allocated() / 1024 ** 2
                 if trainer.device.type == "cuda" else 0.0)
    return {
        "batch_size": batch_size,
        "galaxy_ids": list(batch.galaxy_ids),
        "image_shape": list(batch.images.shape),
        "target_shape": list(batch.target_prob.shape),
        "losses": {k: float(v.detach()) for k, v in losses.items()
                   if torch.is_tensor(v) and v.numel() == 1},
        "batch_load_seconds": round(load_seconds, 3),
        "forward_backward_seconds": round(step_seconds, 3),
        "gradient_norm": grad_norm,
        "parameters_with_gradient": len(grads),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "parameter_checksum_before": before,
        "parameter_checksum_after": after,
        "weights_unchanged": before == after,
        "peak_rss_mb": _peak_rss_mb(),
        "peak_cuda_allocated_mb": round(peak_cuda, 1),
        # np.isfinite() on a tensor that requires grad raises, so detach first: this is the
        # bug that made the first dispatched measurement pass record no numbers at all.
        "finite_losses": all(np.isfinite(float(v.detach())) for k, v in losses.items()
                             if torch.is_tensor(v) and v.numel() == 1),
        "optimizer_steps": 0,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse_cross_contract(dataset, model_config, out_dir: Path,
                           provenance: Dict[str, Any]) -> Dict[str, Any]:
    """A genuine 64^3 checkpoint must not load into the 128^3 model.

    The provenance contract pins the target contract and the model out_vox, and it is the
    guard that actually refuses the load. The state-dict shapes cannot refuse it: the GCBPU
    decoder samples its output coordinates, so a 64^3 and a 128^3 model have exactly the
    same parameter shapes. That is recorded honestly instead of being faked, and it is why
    the contract keys are enforced even when ``strict_contract`` is relaxed.
    """
    config64 = model_config_for(CC.TARGET_CONTRACT)
    model64 = GCBPUModel(config64)
    optimizer64 = torch.optim.AdamW(model64.parameters(), lr=1e-4)
    provenance64 = dict(provenance)
    provenance64.update({
        "target_contract": CC.TARGET_CONTRACT.version,
        "target_n_vox": CC.TARGET_CONTRACT.n_vox,
        "model_out_vox": config64.out_vox,
        "model_config": config64.to_dict(),
    })
    path64 = out_dir / "checkpoint_64x64.pt"
    from galfold.canonical_training import save_checkpoint
    save_checkpoint(path64, model64, optimizer64, None,
                    {"counters": {"epoch": 0, "update": 0, "micro_batches": 0,
                                  "optimizer_steps": 0, "scheduler_steps": 0},
                     "early_stopping": {}, "history": []}, provenance64)

    contract_refused, contract_message = False, ""
    try:
        load_checkpoint(path64, GCBPUModel(model_config), expected=provenance,
                        strict_contract=True)
    except CheckpointMismatch as exc:
        contract_refused, contract_message = True, str(exc)[:300]

    shape_refused, shape_message = False, ""
    try:
        load_checkpoint(path64, GCBPUModel(model_config), expected=None, strict_contract=False)
    except CheckpointMismatch as exc:
        shape_refused, shape_message = True, str(exc)[:300]
    except RuntimeError as exc:          # state-dict shape mismatch
        shape_refused, shape_message = True, f"RuntimeError: {exc}"[:300]

    return {"checkpoint": str(path64), "sha256": _sha256(path64),
            "refused_by_contract": contract_refused, "contract_message": contract_message,
            "refused_by_shapes": shape_refused, "shape_message": shape_message,
            "shapes_identical_by_construction": not shape_refused,
            "refused_by_128_model": contract_refused,
            "note": ("shapes cannot differ between grids because the decoder is coordinate-"
                     "sampled; the provenance keys are the only guard and they do refuse")}


# -------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="128^3 hardware measurement and smoke training")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/full_dr2_128"))
    ap.add_argument("--checkpoints", type=Path, default=Path("/tmp/full_dr2_128_checkpoints"))
    ap.add_argument("--max-updates", type=int, default=20)
    ap.add_argument("--train-galaxies", type=int, default=2)
    ap.add_argument("--val-galaxies", type=int, default=1,
                    help="validation galaxies to read; 0 disables validation explicitly")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=FD.SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--measure-batches", default="1,2",
                    help="micro-batch sizes to measure; measurement stops when peak RSS "
                         "reaches half the memory limit")
    ap.add_argument("--memory-limit-mb", type=float, default=11000.0,
                    help="refuse to start the smoke run if the measured forward+backward "
                         "peak RSS exceeds this (protects a shared runner from an OOM kill)")
    ap.add_argument("--authorize-optimizer-steps", action="store_true",
                    help="required for the 20-update smoke run; nothing updates weights "
                         "without it")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    started_wall = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "started_utc": started_wall,
        "dataset_root": str(args.dataset),
        "hardware": hardware_report(args.device),
        "training_performed": False,
        "test_partition_read": False,
    }

    try:
        dataset = FD.FullDR2Dataset(args.dataset)
    except (CC.ContractError, FD.FullDR2Error) as exc:
        print(f"dataset refused: {exc}", file=sys.stderr)
        return 3
    target = dataset.contract.target
    report["dataset"] = {
        "contract": dataset.contract.as_dict(),
        "target_contract": target.as_dict(),
        "split_membership_sha256": dataset.split_sha,
        "partition_counts": {k: len(v) for k, v in dataset.split.partitions.items()},
        "normalization_version": dataset.normalization.version,
        "normalization_source_split_sha256": dataset.normalization.source_split_sha256,
    }
    if target.n_vox != 128:
        report["refused"] = f"this smoke run requires the 128^3 contract, got {target.version}"
        (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report["refused"], file=sys.stderr)
        return 2

    model_config = model_config_for(target)
    model = GCBPUModel(model_config)
    report["model"] = {"config": model_config.to_dict(),
                       "parameter_count": model.parameter_count(),
                       "checksum_initial": model_parameter_checksum(model),
                       "out_vox": model_config.out_vox}

    measurement_cfg = TrainConfig(batch_size=args.batch_size, grad_accum=args.grad_accum,
                                  limit_train_galaxies=args.train_galaxies,
                                  device=args.device, seed=args.seed, authorize_run=False)
    measurement_trainer = Trainer(model, dataset, model_config, measurement_cfg)
    sizes = [int(value) for value in str(args.measure_batches).split(",") if value.strip()]
    measurements: Dict[str, Any] = {}
    skipped: List[Dict[str, Any]] = []
    for size in sizes:
        peak = max([entry.get("peak_rss_mb", 0.0) for entry in measurements.values()] or [0.0])
        if peak > 0.5 * args.memory_limit_mb:
            skipped.append({"batch_size": size,
                            "reason": f"peak RSS {peak:.0f} MB already above half the "
                                      f"{args.memory_limit_mb:.0f} MB limit"})
            continue
        try:
            measurements[f"batch_{size}"] = measure_batch(
                measurement_trainer, batch_size=size,
                limit=measurement_cfg.limit_train_galaxies)
        except (RuntimeError, MemoryError) as exc:      # CUDA OOM or a caught allocation error
            skipped.append({"batch_size": size,
                            "reason": f"{type(exc).__name__}: {exc}"[:300]})
    report["measurement"] = {
        **measurements,
        "skipped": skipped,
        "notes": ("no optimizer step; 128^3 target is 8x the voxels of 64^3, and these are "
                  "the numbers that size the micro-batch, not the 64^3 configuration"),
    }

    measured_peak = max([entry.get("peak_rss_mb", 0.0) for key, entry in
                         report["measurement"].items()
                         if key.startswith("batch_")] or [0.0])
    report["measurement"]["peak_rss_across_batches_mb"] = measured_peak
    if measured_peak > args.memory_limit_mb:
        report["smoke"] = {
            "executed": False,
            "reason": (f"measured peak RSS {measured_peak:.0f} MB exceeds the configured "
                       f"limit {args.memory_limit_mb:.0f} MB; a 128^3 smoke run on this "
                       f"device would OOM rather than fail cleanly"),
            "blocked": "memory",
        }
        (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report["smoke"]["reason"], file=sys.stderr)
        return 0

    if not args.authorize_optimizer_steps:
        report["smoke"] = {"executed": False,
                           "reason": "no --authorize-optimizer-steps; measurement only"}
        (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"measurement": report["measurement"]["batch_1"]["losses"],
                          "smoke": "not authorised"}, indent=1))
        return 0

    # Validation is genuine or it is absent, never silent: the batcher reads the first
    # ``limit_val_galaxies`` validation galaxies in split order, so those are the ones that
    # must exist on disk for an evaluation to happen at all.
    validation = {"requested": args.val_galaxies, "exercised": False, "available": []}
    if args.val_galaxies > 0:
        for galaxy_id in dataset.split.partitions.get("val", [])[:args.val_galaxies]:
            try:
                dataset.load(int(galaxy_id), partition="val")
            except Exception as exc:  # noqa: BLE001 - absence is recorded, not hidden
                validation["reason"] = f"{type(exc).__name__}: {exc}"[:300]
                break
            validation["available"].append(int(galaxy_id))
        validation["exercised"] = len(validation["available"]) == args.val_galaxies
        if not validation["exercised"]:
            validation.setdefault(
                "reason",
                "the first validation galaxies in split order have no 128^3 tensors; acquire "
                "them (--galaxies-ids) before claiming a validation signal from this run")

    steps_per_epoch = max(1, math.ceil(args.train_galaxies / args.batch_size / args.grad_accum))
    epochs = math.ceil(args.max_updates / steps_per_epoch)
    smoke_cfg = TrainConfig(batch_size=args.batch_size, grad_accum=args.grad_accum,
                            epochs=epochs, max_updates=args.max_updates,
                            limit_val_galaxies=(args.val_galaxies if validation["exercised"]
                                                else None),
                            limit_train_galaxies=args.train_galaxies,
                            eval_every_updates=(args.eval_every if validation["exercised"]
                                                else args.max_updates + 1),
                            checkpoint_every_updates=args.checkpoint_every,
                            warmup_updates=5, patience=10, seed=args.seed,
                            device=args.device, authorize_run=True).validate()
    trainer = Trainer(model, dataset, model_config, smoke_cfg, out_dir=args.checkpoints)
    wall_started = time.perf_counter()
    result = trainer.fit()
    wall_seconds = time.perf_counter() - wall_started
    checkpoint = args.checkpoints / "checkpoint.pt"

    # ---- reload verification
    reloaded = GCBPUModel(model_config)
    reloaded.to(trainer.device)
    state = load_checkpoint(checkpoint, reloaded, expected=trainer.provenance)
    reload_checksum = model_parameter_checksum(reloaded)
    trained_checksum = model_parameter_checksum(trainer.model)
    reload_matches = reload_checksum == trained_checksum
    provenance_matches = state["provenance"] == trainer.provenance

    # ---- baselines on the same galaxies (train-only fit)
    baselines: Dict[str, Any] = {}
    try:
        constant = ConstantMassBaseline().fit(dataset, limit=args.train_galaxies,
                                              model_config=model_config)
        band = BandSumBaseline().fit(dataset, limit=args.train_galaxies,
                                     model_config=model_config)
        baselines = {"constant_mass": constant.as_dict(), "band_sum": band.as_dict()}
    except Exception as exc:  # noqa: BLE001
        baselines = {"error": f"{type(exc).__name__}: {exc}"}

    report["smoke"] = {
        "executed": True,
        "authorised_by": "mission 7 (owner authorisation for 20 smoke-run optimizer updates)",
        "train_config": smoke_cfg.as_dict(),
        "counters": result["counters"],
        "history": result["history"],
        "early_stopping": result["early_stopping"],
        "optimizer_steps": result["counters"]["optimizer_steps"],
        "optimizer_steps_expected": args.max_updates,
        "steps_per_epoch": steps_per_epoch,
        "epochs_configured": epochs,
        "grad_accum": args.grad_accum,
        "effective_batch_galaxies": args.batch_size * args.grad_accum,
        "optimizer_steps_match": result["counters"]["optimizer_steps"] == args.max_updates,
        "wall_seconds": round(wall_seconds, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "peak_cuda_allocated_mb": (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                                   if trainer.device.type == "cuda" else 0.0),
        "partition_counts": {k: len(v) for k, v in dataset.split.partitions.items()},
        "galaxies_seen": sorted(int(g) for g in trainer.train_batcher(0).galaxy_ids),
        "validation": validation,
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": _sha256(checkpoint),
            "reloaded_checksum_matches": reload_matches,
            "provenance_matches": provenance_matches,
            "provenance_pins": {
                "dataset": trainer.provenance["dataset"],
                "target_contract": trainer.provenance["target_contract"],
                "split_membership_sha256": trainer.provenance["split_membership_sha256"],
                "normalization_version": trainer.provenance["normalization_version"],
                "model_out_vox": trainer.provenance["model_out_vox"],
                "checkpoint_contract_keys": list(__import__(
                    "galfold.canonical_training", fromlist=["CONTRACT_KEYS"]).CONTRACT_KEYS),
            },
        },
        "cross_contract": _refuse_cross_contract(dataset, model_config, args.checkpoints,
                                                 trainer.provenance),
        "baselines_fit_on": "train (first %d galaxies)" % args.train_galaxies,
        "baselines": baselines,
        "test_partition_read": False,
    }
    report["training_performed"] = True
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    finite_history = all(np.isfinite(float(record.get("train_loss", float("nan"))))
                         for record in result["history"])
    report["passed"] = bool(report["smoke"]["optimizer_steps_match"] and reload_matches
                            and provenance_matches and finite_history
                            and report["smoke"]["cross_contract"]["refused_by_contract"])
    (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer_steps": report["smoke"]["optimizer_steps"],
                      "checkpoint_sha256": report["smoke"]["checkpoint"]["sha256"][:16],
                      "reload_matches": reload_matches,
                      "cross_contract_refused":
                          report["smoke"]["cross_contract"]["refused_by_contract"],
                      "passed": report["passed"]}, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
