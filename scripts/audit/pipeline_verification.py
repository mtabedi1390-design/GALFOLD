#!/usr/bin/env python
"""End-to-end verification of the canonical training pipeline without any optimizer update.

What it proves, in one reproducible run:

1. a contract-shaped dataset is read through the real ``CanonicalDataset`` loader;
2. the Version 1 model consumes it through the adapter (forward + backward);
3. the training-loop mechanics (accumulation windows, scheduler per update, early
   stopping, checkpoint writes) execute with an injected no-op step, so the weights stay
   byte-identical and the parameter checksum is reported before and after;
4. a checkpoint is written, reloaded, and its weights, counters and optimizer state are
   verified -- and a contract mismatch is rejected;
5. the pipeline refuses the test partition and refuses to train without authorisation.

Nothing here calls ``optimizer.step()``. The dataset is synthetic on purpose: the real
Cohort-128 tensors are built in CI and must not be regenerated or copied into the repo.

Usage::

    python scripts/audit/pipeline_verification.py --out docs/evidence/canonical_training_pipeline
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_training import (  # noqa: E402
    AuthorizationError,
    CanonicalBatcher,
    CheckpointMismatch,
    PartitionViolation,
    Trainer,
    TrainConfig,
    build_provenance,
    model_parameter_checksum,
    v1_model_config,
)
from galfold.gcbpu import GCBPUModel  # noqa: E402

PREPARED_COMMAND = (
    "python scripts/train/canonical_pilot.py "
    "--dataset /path/to/cohort128_tensors "
    "--out /tmp/canonical_smoke "
    "--preset smoke "
    "--authorize-optimizer-steps"
)


def build_synthetic_dataset(root: Path, n_train: int = 2, n_val: int = 1,
                            n_test: int = 1) -> CC.CanonicalDataset:
    """Write a contract-shaped dataset: same manifest, normalisation and npz layout."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "galaxies").mkdir(exist_ok=True)
    ids = {"train": list(range(1, n_train + 1)),
           "val": list(range(1001, 1001 + n_val)),
           "test": list(range(2001, 2001 + n_test))}
    normalization = {
        "version": CC.PREPROCESSING_VERSION,
        "transform": "asinh(x/scale); then (f - centre)/spread",
        "bands": list(CC.BANDS),
        "scale_mjy_sr": {band: 0.0125 for band in CC.BANDS},
        "centre": {band: 0.0 for band in CC.BANDS},
        "spread": {band: 1.0 for band in CC.BANDS},
        "source_split_sha256": CC.SPLIT_SHA256,
        "fit_partitions": ["train"],
        "unit_in": "MJy/sr",
        "unit_out": "dimensionless",
        "n_images_fitted": 5 * len(ids["train"]),
    }
    (root / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
    manifest = {
        "schema": "galfold.cohort128_loader.dataset/v1",
        "provenance": "synthetic fixture for verification only; not a dataset artifact",
        "data_contract_version": CC.DATA_CONTRACT_VERSION,
        "split_membership_sha256": CC.SPLIT_SHA256,
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
        "normalization_version": normalization["version"],
        "target_contract": {"version": CC.TARGET_CONTRACT.version,
                            "extent_kpc": CC.TARGET_CONTRACT.extent_kpc,
                            "n_vox": CC.TARGET_CONTRACT.n_vox,
                            "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
                            "axis_order": list(CC.TARGET_CONTRACT.axis_order)},
        "partitions": ids,
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    n_vox = CC.TARGET_CONTRACT.n_vox
    for partition, galaxy_ids in ids.items():
        for galaxy_id in galaxy_ids:
            rng = np.random.default_rng([2027, galaxy_id])
            arrays = {f"images_{view}": (rng.random((len(CC.BANDS), 100, 100)) * 0.01)
                      .astype(np.float32) for view in CC.VIEWS}
            mass = float(10 ** (9.5 + 0.5 * (galaxy_id % 4)))
            target = rng.random((n_vox,) * 3)
            target = (target / target.sum() * mass).astype(np.float32)
            arrays["target"] = target
            meta = {
                "galaxy_id": galaxy_id, "partition": partition, "snapshot": CC.SNAPSHOT,
                "populations": {"genuine_mass_msun": mass / 0.98, "n_particles_total": 1000,
                                "n_genuine": 950, "n_wind": 50},
                "target_diagnostics": {"in_domain_mass_msun": float(target.sum()),
                                       "out_of_domain_mass_msun": mass * 0.02 / 0.98,
                                       "out_of_domain_fraction": 0.02,
                                       "n_particles_in_domain": 940,
                                       "n_particles_out_of_domain": 10},
                "provenance": {"view_contract": CC.VIEW_CONTRACT_VERSION,
                               "split_membership_sha256": CC.SPLIT_SHA256},
            }
            np.savez_compressed(root / "galaxies" / f"{galaxy_id}.npz",
                                meta=np.array(json.dumps(meta)), **arrays)
    split = CC.CanonicalSplit(partitions={k: tuple(v) for k, v in ids.items()},
                              membership_sha256=CC.SPLIT_SHA256, seed=2027,
                              source_path=str(root / "dataset_manifest.json"))
    return CC.CanonicalDataset(root, split=split)


def load_cli():
    path = REPO / "scripts" / "train" / "canonical_pilot.py"
    spec = importlib.util.spec_from_file_location("canonical_pilot_cli", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "docs/evidence/canonical_training_pipeline")
    ap.add_argument("--work", type=Path, default=None,
                    help="scratch directory (default: a temporary directory)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Seed before the model exists so the parameter checksum is reproducible across runs.
    torch.manual_seed(2027)
    np.random.seed(2027)
    import random as _random
    _random.seed(2027)

    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="galfold_verify_"))
    dataset_root = work / "synthetic_dataset"
    dataset = build_synthetic_dataset(dataset_root)

    model_config = v1_model_config()
    model = GCBPUModel(model_config)
    checksum_initial = model_parameter_checksum(model)

    report: Dict[str, object] = {
        "schema": "galfold.canonical_training.verification/v1",
        "dataset": {
            "root": str(dataset_root),
            "synthetic": True,
            "partition_counts": {k: len(v) for k, v in dataset.split.partitions.items()},
            "split_membership_sha256": dataset.split_sha,
            "normalization_version": dataset.normalization.version,
        },
        "model": {
            "config": model_config.to_dict(),
            "parameter_count": model.parameter_count(),
            "checksum_initial": checksum_initial,
        },
        "optimizer_steps_executed": 0,
        "prepared_command": PREPARED_COMMAND,
    }

    # -- 1. one real forward/backward through the contract -----------------
    train_batcher = CanonicalBatcher(dataset, model_config, batch_size=1, partition="train",
                                     seed=2027, limit=2)
    batch = next(iter(train_batcher.batches()))
    from galfold.canonical_training import v1_objective
    model.train()
    outputs = model(batch.images, batch.cameras, batch.available)
    losses = v1_objective(outputs, batch, model_config)
    losses["total"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    report["forward_backward"] = {
        "galaxy_ids": list(batch.galaxy_ids),
        "images_shape": list(batch.images.shape),
        "target_prob_shape": list(batch.target_prob.shape),
        "log_sigma_shape": list(outputs["log_sigma"].shape),
        "shape_loss": float(losses["shape"].detach()),
        "mass_nll": float(losses["mass"].detach()),
        "total_loss": float(losses["total"].detach()),
        "gradient_norm": float(torch.sqrt(sum((g ** 2).sum() for g in grads))),
        "parameters_with_gradient": len(grads),
        "parameters_without_gradient": [n for n, p in model.named_parameters() if p.grad is None],
    }
    for parameter in model.parameters():
        parameter.grad = None
    report["model"]["checksum_after_backward"] = model_parameter_checksum(model)

    # -- 2. loop mechanics with an injected no-op step ---------------------
    config = TrainConfig(batch_size=1, grad_accum=2, epochs=3, warmup_updates=2,
                         eval_every_updates=1, checkpoint_every_updates=1, seed=2027,
                         limit_train_galaxies=2, authorize_run=True).validate()
    trainer = Trainer(model, dataset, model_config, config, out_dir=work / "run",
                      step_fn=lambda: None)
    before_loop = model_parameter_checksum(model)
    result = trainer.fit(max_updates=2)
    after_loop = model_parameter_checksum(model)
    report["loop_mechanics"] = {
        "planned_updates": trainer._planned_updates(),
        "batches_per_epoch": trainer._batches_per_epoch(),
        "counters": result["counters"],
        "history": result["history"],
        "early_stopping": result["early_stopping"],
        "checksum_before": before_loop,
        "checksum_after": after_loop,
        "weights_unchanged": before_loop == after_loop,
        "checkpoint_written": (work / "run" / "checkpoint.pt").exists(),
    }

    # -- 3. checkpoint round trip ------------------------------------------
    checkpoint = work / "run" / "checkpoint.pt"
    fresh = GCBPUModel(model_config)
    fresh_checksum = model_parameter_checksum(fresh)
    state = trainer.load(checkpoint) if checkpoint.exists() else {}
    reloaded = GCBPUModel(model_config)
    from galfold.canonical_training import load_checkpoint
    expected = build_provenance(dataset, model_config)
    loaded = load_checkpoint(checkpoint, reloaded, expected=expected) if checkpoint.exists() else {}
    report["checkpoint"] = {
        "path": str(checkpoint),
        "bytes": checkpoint.stat().st_size if checkpoint.exists() else 0,
        "fresh_model_checksum": fresh_checksum,
        "reloaded_checksum": model_parameter_checksum(reloaded) if checkpoint.exists() else None,
        "round_trip_ok": (checkpoint.exists()
                          and model_parameter_checksum(reloaded) == after_loop),
        "warnings": loaded.get("warnings", []),
        "provenance_keys": sorted((loaded.get("provenance") or {}).keys()),
        "counters_restored": state.get("trainer", {}).get("counters", {}),
    }

    # -- 4. refusals --------------------------------------------------------
    refusals: Dict[str, str] = {}
    try:
        CanonicalBatcher(dataset, model_config, 1, partition="test")
    except PartitionViolation as exc:
        refusals["test_partition"] = str(exc)[:160]
    unauthorised = Trainer(GCBPUModel(model_config), dataset, model_config,
                           TrainConfig(batch_size=1, grad_accum=1, epochs=1,
                                       limit_train_galaxies=1).validate(),
                           step_fn=lambda: None)
    try:
        unauthorised.fit(max_updates=1)
    except AuthorizationError as exc:
        refusals["training_without_authorization"] = str(exc)[:160]
    other = dict(expected)
    other["split_membership_sha256"] = "0" * 64
    try:
        load_checkpoint(checkpoint, GCBPUModel(model_config), expected=other)
    except CheckpointMismatch as exc:
        refusals["checkpoint_contract_mismatch"] = str(exc)[:160]
    report["refusals"] = refusals
    report["optimizer_steps_executed"] = int(trainer.counters["optimizer_steps"])

    # -- 5. CLI dry-run through the real loader ----------------------------
    cli = load_cli()
    original_open = cli._open_dataset
    cli._open_dataset = lambda path: dataset
    try:
        dry_code = cli.main(["--dataset", str(dataset_root), "--out", str(work / "dry"),
                             "--dry-run", "--limit-train-galaxies", "1", "--max-updates", "1"])
    finally:
        cli._open_dataset = original_open
    dry_report = {}
    dry_path = work / "dry" / "dry_run.json"
    if dry_path.exists():
        dry_report = json.loads(dry_path.read_text())
    report["cli_dry_run"] = {
        "exit_code": dry_code,
        "weights_unchanged": dry_report.get("weights_unchanged"),
        "gradient_norm_total": dry_report.get("gradient_norm_total"),
        "parameter_checksum_before": dry_report.get("parameter_checksum_before"),
        "parameter_checksum_after": dry_report.get("parameter_checksum_after"),
        "run_config": (json.loads((work / "dry" / "run_config.json").read_text())
                       if (work / "dry" / "run_config.json").exists() else None),
    }
    cli._open_dataset = lambda path: dataset
    try:
        report["cli_authorization_exit_code"] = cli.main(
            ["--dataset", str(dataset_root), "--out", str(work / "refuse"), "--preset", "smoke"])
    finally:
        cli._open_dataset = original_open

    # -- 6. integrity summary ---------------------------------------------
    final = model_parameter_checksum(model)
    report["integrity"] = {
        "checksum_initial": checksum_initial,
        "checksum_after_backward": report["model"].get("checksum_after_backward"),
        "checksum_after_loop": after_loop,
        "checksum_final": final,
        "all_equal": len({checksum_initial, report["model"].get("checksum_after_backward"),
                          after_loop, final}) == 1,
        "optimizer_state_entries_after_verification": len(
            trainer.optimizer.state_dict()["state"]),
    }
    report["verdict"] = ("IMPLEMENTED — AWAITING OWNER-AUTHORIZED SMOKE RUN"
                         if report["integrity"]["all_equal"]
                         and report["checkpoint"]["round_trip_ok"]
                         and report["cli_dry_run"]["exit_code"] == 0
                         else "CONDITIONALLY IMPLEMENTED — BLOCKERS REMAIN")

    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verdict": report["verdict"],
                      "parameter_checksum": final[:16],
                      "integrity_all_equal": report["integrity"]["all_equal"],
                      "checkpoint_round_trip": report["checkpoint"]["round_trip_ok"],
                      "cli_dry_run_exit": dry_code,
                      "refusals": sorted(refusals)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
