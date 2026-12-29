#!/usr/bin/env python3
"""Authorised R2-OM3D real-cohort training entrypoint.

This script accepts only the canonical Cohort-128 tensor contract. It runs a
one-step CUDA optimizer smoke on a real train galaxy, then starts a fresh
FP32 training run. The test partition is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold.r2_adapter import to_r2_inputs  # noqa: E402
from galfold.r2_metrics import summarise_rows  # noqa: E402
from galfold.r2_om3d import R2OM3D  # noqa: E402
from galfold.r2_training import (  # noqa: E402
    IMAGE_CONTROL_FREE,
    IMAGE_CONTROL_MATCHED,
    IMAGE_CONTROL_SHUFFLED,
    R2Trainer,
    build_r2_provenance,
    constant_mass_baseline_rows,
    evaluate_partition,
    model_parameter_checksum,
    r2_model_config,
)
from galfold.canonical_training import TrainConfig  # noqa: E402


EXPECTED_SPLIT = "cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe"
EXPECTED_PARAMETER_COUNT = 6_011_522
ALLOWED_VIEW_VERSIONS = {
    "cohort128-views/published-los-v1",
    "cohort128-views/effective-operator-v2",
}
DEAD_PARAMETER_PREFIXES = (
    "encoder.down1.",
    "encoder.stage2.",
    "encoder.down2.",
    "encoder.stage3.",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # grid_sample backward may use nondeterministic CUDA atomics. We seed all
    # RNGs and freeze the data order, but do not claim bitwise CUDA determinism.
    torch.use_deterministic_algorithms(False)
    return {
        "seed": seed,
        "python_numpy_torch_seeded": True,
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "bitwise_cuda_determinism_claimed": False,
    }


def open_and_validate_dataset(root: Path):
    dataset = CC.CanonicalDataset(root)
    manifest = dataset.manifest
    counts = {name: len(ids) for name, ids in dataset.split.partitions.items()}
    if counts != {"train": 89, "val": 21, "test": 18}:
        raise RuntimeError(f"unexpected Cohort-128 partition counts: {counts}")
    if dataset.split.membership_sha256 != EXPECTED_SPLIT:
        raise RuntimeError("loaded split checksum differs from the frozen Cohort-128 membership")
    if manifest.get("split_membership_sha256") != EXPECTED_SPLIT:
        raise RuntimeError("dataset manifest split checksum mismatch")
    if manifest.get("data_contract_version") != CC.DATA_CONTRACT_VERSION:
        raise RuntimeError("dataset data-contract version mismatch")
    if manifest.get("target_contract", {}).get("version") != CC.TARGET_CONTRACT.version:
        raise RuntimeError("dataset target-contract version mismatch")
    if manifest.get("view_contract_version") not in ALLOWED_VIEW_VERSIONS:
        raise RuntimeError("dataset source view-contract version is unsupported")
    input_contract = manifest.get("input_contract") or {}
    if input_contract.get("image_plane_transform") != [[-1, 0], [0, 1]]:
        raise RuntimeError("canonical image-plane transform is not the frozen x-mirror")
    if input_contract.get("transform_applied_at") != "ingestion":
        raise RuntimeError("image-plane transform is not recorded as applied at ingestion")
    if input_contract.get("unit") != "MJy/sr":
        raise RuntimeError("image intensity unit must remain MJy/sr")
    if dataset.normalization is None:
        raise RuntimeError("train-only normalization did not load")
    if dataset.normalization.fit_partitions != ("train",):
        raise RuntimeError("normalization was not fitted on train only")
    if dataset.normalization.source_split_sha256 != EXPECTED_SPLIT:
        raise RuntimeError("normalization belongs to a different split")
    if manifest.get("camera_contract", {}).get("geometry_verified") is not False:
        raise RuntimeError("geometry_verified must remain false until independent closure")

    # Read exactly one train and one validation sample as a real-byte adapter
    # preflight. The Test partition is not loaded or inspected.
    model_config = r2_model_config()
    for partition in ("train", "val"):
        galaxy_id = int(dataset.split.partitions[partition][0])
        sample = dataset.load(galaxy_id, partition=partition)
        adapted = to_r2_inputs(sample, model_config, dataset=dataset)
        if adapted["images"].shape != (1, 4, 5, 100, 100):
            raise RuntimeError(f"R2 input shape mismatch for {partition}/{galaxy_id}")
        if adapted["target_prob"].shape != (1, 1, 64, 64, 64):
            raise RuntimeError(f"R2 target shape mismatch for {partition}/{galaxy_id}")
        if not np.isfinite(adapted["images"]).all():
            raise RuntimeError(f"non-finite R2 images for {partition}/{galaxy_id}")
        if not np.isfinite(adapted["target_prob"]).all():
            raise RuntimeError(f"non-finite R2 target for {partition}/{galaxy_id}")
        # Regression assertion against the real canonical bytes: the adapter's
        # input plane must equal the stored normalized plane byte-for-byte.
        stored = dataset.model_input(sample, "O1")
        if not np.array_equal(adapted["images"][0, 0], stored):
            raise RuntimeError("R2 adapter changed the already-canonical image plane")
        if not np.isclose(float(adapted["target_prob"].sum()), 1.0, atol=1e-6):
            raise RuntimeError("R2 target probability does not sum to one")
    return dataset, counts, model_config


def model_parameter_count(model: torch.nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def run_real_cuda_smoke(dataset, model_config, seed: int, device: str) -> dict[str, Any]:
    seed_record = seed_everything(seed)
    model = R2OM3D(model_config)
    count = model_parameter_count(model)
    if count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"R2 parameter count is {count}, expected {EXPECTED_PARAMETER_COUNT}")
    smoke_config = TrainConfig(
        batch_size=1,
        grad_accum=1,
        lr=3e-4,
        epochs=1,
        warmup_updates=1,
        eval_every_updates=2,
        checkpoint_every_updates=10_000,
        seed=seed,
        device=device,
        dtype="float32",
        max_updates=1,
        authorize_run=True,
    )
    trainer = R2Trainer(model, dataset, model_config, smoke_config, out_dir=None)
    before = model_parameter_checksum(model)
    started = time.perf_counter()
    result = trainer.fit(max_updates=1)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    after = model_parameter_checksum(model)
    if int(result["counters"].get("optimizer_steps", 0)) != 1:
        raise RuntimeError("real-data CUDA smoke did not execute exactly one optimizer step")
    if before == after:
        raise RuntimeError("real-data CUDA smoke optimizer step did not change model parameters")
    missing = trainer.verify_batch(partition="train")["parameters_without_gradient"]
    unexpected = [name for name in missing if not name.startswith(DEAD_PARAMETER_PREFIXES)]
    if unexpected:
        raise RuntimeError(f"unexpected parameters without gradients: {unexpected[:10]}")
    return {
        "schema": "galfold.r2_gpu_smoke/v1",
        "passed": True,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "parameter_count": count,
        "optimizer_steps": int(result["counters"]["optimizer_steps"]),
        "step_wall_time_s": round(elapsed, 4),
        "weights_changed": before != after,
        "parameters_without_gradient_count": len(missing),
        "known_inactive_parameter_prefixes": list(DEAD_PARAMETER_PREFIXES),
        "unexpected_parameters_without_gradient": unexpected,
        "seed": seed_record,
        "dataset_partition": "train",
        "dataset_is_real_canonical_cohort": True,
        "test_partition_read": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-every-updates", type=int, default=10)
    parser.add_argument("--checkpoint-every-updates", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=Path, default=None,
                        help="verified R2 checkpoint to resume from at its saved epoch/window cursor")
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args()

    if not args.authorize_run:
        raise SystemExit("refusing optimizer updates without --authorize-run")
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("R2 training requires an actual CUDA device; CPU fallback is forbidden")
    if args.max_updates < 1:
        raise SystemExit("--max-updates must be positive")
    if args.batch_size != 1 or args.grad_accum != 2:
        raise SystemExit("the initial real-cohort run is pinned to batch_size=1 and grad_accum=2")
    if args.seed != 2027:
        raise SystemExit("the initial real-cohort run is pinned to seed 2027")
    if args.eval_every_updates != 10 or args.checkpoint_every_updates != 25:
        raise SystemExit("validation/checkpoint cadence must remain 10/25 updates")

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed_record = seed_everything(args.seed)
    dataset, counts, model_config = open_and_validate_dataset(args.dataset)
    smoke = run_real_cuda_smoke(dataset, model_config, args.seed, args.device)
    (args.out / "r2_gpu_smoke.json").write_text(
        json.dumps(smoke, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Re-seed and construct a fresh model: the smoke update is only a hardware
    # and data-path acceptance gate, not a warm start for the recorded run.
    seed_record = seed_everything(args.seed)
    model = R2OM3D(model_config)
    parameter_count = model_parameter_count(model)
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"R2 parameter count is {parameter_count}, expected {EXPECTED_PARAMETER_COUNT}")

    train_config = TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=3e-5,
        weight_decay=1e-4,
        epochs=200,
        warmup_updates=10,
        eval_every_updates=args.eval_every_updates,
        checkpoint_every_updates=args.checkpoint_every_updates,
        seed=args.seed,
        device=args.device,
        dtype="float32",
        max_updates=args.max_updates,
        authorize_run=True,
    )
    trainer = R2Trainer(
        model,
        dataset,
        model_config,
        train_config,
        out_dir=args.out,
    )
    preflight = trainer.verify_batch(partition="train")
    missing = list(preflight["parameters_without_gradient"])
    unexpected = [name for name in missing if not name.startswith(DEAD_PARAMETER_PREFIXES)]
    if unexpected:
        raise RuntimeError(f"unexpected inactive parameters before training: {unexpected[:10]}")
    parameter_map = dict(model.named_parameters())
    inactive_count = sum(int(parameter_map[name].numel()) for name in missing)

    train_started = time.perf_counter()
    fit = trainer.fit(resume_from=args.resume)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_started
    counters = dict(fit["counters"])
    if int(counters.get("optimizer_steps", 0)) < args.max_updates:
        raise RuntimeError(
            f"training stopped at {counters.get('optimizer_steps')} updates, "
            f"below the required {args.max_updates}"
        )

    # All final scientific metrics use validation only. The test partition is
    # deliberately never passed to a loader, evaluator, baseline, or control.
    validation = {}
    for control in (IMAGE_CONTROL_MATCHED, IMAGE_CONTROL_SHUFFLED, IMAGE_CONTROL_FREE):
        result = evaluate_partition(
            model,
            dataset,
            partition="val",
            batch_size=1,
            seed=args.seed,
            control=control,
        )
        validation[control] = {
            "aggregate": result["aggregate"],
            "strata": result["strata"],
            "rows": result["rows"],
        }
    baseline_rows = constant_mass_baseline_rows(
        dataset,
        partition="val",
        train_partition="train",
    )
    baseline_errors = [
        abs(float(row["log_mass_pred"]) - float(row["log_mass_true"])) / float(np.log(10.0))
        for row in baseline_rows
    ]
    baseline = {
        "name": "training_median_constant_mass",
        "n_validation": len(baseline_rows),
        "median_abs_log_mass_error_dex": float(np.median(baseline_errors)),
        "rows": baseline_rows,
    }

    checkpoint = args.out / "checkpoint.pt"
    if not checkpoint.is_file():
        raise RuntimeError("R2Trainer did not persist checkpoint.pt")
    checkpoint_sha = sha256_file(checkpoint)
    post_checksum = model_parameter_checksum(model)
    provenance = trainer.provenance
    history = list(fit["history"])
    final_validation = validation[IMAGE_CONTROL_MATCHED]["aggregate"]
    runtime = {
        "python": sys.version,
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3),
        "cpu_count": os.cpu_count(),
    }
    summary = {
        "schema": "galfold.r2_real_cohort_training/v1",
        "status": "passed",
        "reasons": [],
        "parameter_count": parameter_count,
        "model": {
            "name": "R2-OM3D",
            "parameter_count": parameter_count,
            "model_config": model_config.to_dict(),
            "parameter_checksum_before": preflight["parameter_checksum_before"],
            "parameter_checksum_after": post_checksum,
            "parameters_without_gradient_count": len(missing),
            "inactive_parameter_count": inactive_count,
            "inactive_parameter_prefixes": list(DEAD_PARAMETER_PREFIXES),
        },
        "dataset": {
            "root_name": args.dataset.name,
            "data_contract_version": dataset.manifest.get("data_contract_version"),
            "source_view_contract_version": dataset.manifest.get("view_contract_version"),
            "target_contract": dataset.manifest.get("target_contract", {}).get("version"),
            "split_membership_sha256": dataset.split.membership_sha256,
            "partition_counts": counts,
            "normalization_version": dataset.normalization.version,
            "normalization_fit_partitions": list(dataset.normalization.fit_partitions),
            "image_transform_applied_at": (
                dataset.manifest.get("input_contract", {}).get("transform_applied_at")
            ),
            "geometry_verified": bool(
                (dataset.manifest.get("camera_contract") or {}).get("geometry_verified", False)
            ),
            "is_real_canonical_cohort": True,
        },
        "split_membership_sha256": dataset.split.membership_sha256,
        "partition_counts": counts,
        "train_config": train_config.as_dict(),
        "counters": counters,
        "history": history,
        "early_stopping": fit["early_stopping"],
        "final_validation": final_validation,
        "validation_controls": {
            "matched": validation[IMAGE_CONTROL_MATCHED]["aggregate"],
            "shuffled": validation[IMAGE_CONTROL_SHUFFLED]["aggregate"],
            "image_free": validation[IMAGE_CONTROL_FREE]["aggregate"],
        },
        "constant_mass_baseline": {
            key: value for key, value in baseline.items() if key != "rows"
        },
        "smoke": smoke,
        "runtime": runtime,
        "seed": seed_record,
        "test_partition_read": False,
        "checkpoint": checkpoint.name,
        "resumed_from": str(args.resume) if args.resume is not None else None,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_sha,
        "repo_sha": provenance.get("repo_sha"),
        "provenance": provenance,
        "train_wall_time_s": round(train_seconds, 3),
        "total_wall_time_s": round(time.perf_counter() - started, 3),
    }
    metrics = {
        "schema": "galfold.r2_validation_metrics/v1",
        "partition": "val",
        "test_partition_read": False,
        "validation_controls": validation,
        "constant_mass_baseline": baseline,
    }
    (args.out / "r2_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    summary_path = args.out / "r2_train_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": summary["status"],
        "parameter_count": parameter_count,
        "optimizer_steps": counters.get("optimizer_steps"),
        "split_membership_sha256": dataset.split.membership_sha256,
        "test_partition_read": False,
        "final_validation": final_validation,
        "checkpoint_sha256": checkpoint_sha,
        "train_wall_time_s": summary["train_wall_time_s"],
    }, indent=2, sort_keys=True, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
