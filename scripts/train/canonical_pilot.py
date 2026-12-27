#!/usr/bin/env python
"""CLI entry point for the canonical Version 1 training pipeline.

Two modes, deliberately separated:

``--dry-run``
    Load the dataset through the contract, build the Version 1 model, push one batch
    through forward and backward, and report shapes, losses, gradient coverage and the
    parameter checksum before/after. **No optimiser step is executed.** This is what CI
    and a reviewer run.

*(no flag)*
    The same pipeline with the training loop. It refuses to start unless
    ``--authorize-optimizer-steps`` is given, because the loop performs optimizer updates
    and a run is an owner-authorised action, not an agent default.

The prepared two-galaxy / 20-update CPU smoke experiment is::

    python scripts/train/canonical_pilot.py \\
        --dataset /path/to/cohort128_tensors \\
        --out /tmp/canonical_smoke \\
        --preset smoke \\
        --authorize-optimizer-steps

It is **not** executed by this mission.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_training import (  # noqa: E402
    AuthorizationError,
    PipelineError,
    Trainer,
    TrainConfig,
    build_provenance,
    model_parameter_checksum,
    v1_model_config,
)
from galfold.gcbpu import GCBPUModel  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True,
                    help="canonical tensor root (dataset_manifest.json + galaxies/ + normalization.json)")
    ap.add_argument("--out", type=Path, default=Path("/tmp/canonical_pilot"),
                    help="output directory for config, provenance and checkpoints")
    ap.add_argument("--preset", choices=("smoke", "full"), default=None,
                    help="smoke = 2 galaxies, 20 updates, 1 epoch; full = the 200-epoch configuration")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--limit-train-galaxies", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="verification only: forward/backward on one batch, no optimiser step")
    ap.add_argument("--authorize-optimizer-steps", action="store_true",
                    help="required to run the training loop; performs optimizer updates")
    ap.add_argument("--check-only", action="store_true",
                    help="load the dataset, print provenance and split counts, then exit")
    return ap


def _open_dataset(path: Path) -> CC.CanonicalDataset:
    """Open the canonical dataset through the contract.

    Kept as a seam so tests can supply a dataset whose split file is synthetic: the
    split membership hash is a contracted constant, so a fabricated split cannot be
    written to disk without lying about it.
    """
    return CC.CanonicalDataset(path)


def _config_from_args(args: argparse.Namespace) -> TrainConfig:
    fields = dict(
        batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
        epochs=args.epochs, max_updates=args.max_updates,
        limit_train_galaxies=args.limit_train_galaxies, eval_every_updates=args.eval_every,
        seed=args.seed, authorize_run=bool(args.authorize_optimizer_steps),
    )
    if args.preset == "smoke":
        fields.update(batch_size=1, grad_accum=2, epochs=1, max_updates=20,
                      limit_train_galaxies=2, eval_every_updates=10)
    elif args.preset == "full":
        fields.update(batch_size=2, grad_accum=8, epochs=200, max_updates=None,
                      limit_train_galaxies=None, eval_every_updates=25)
    return TrainConfig(**fields).validate()


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        dataset = _open_dataset(Path(args.dataset))
    except CC.ContractError as exc:
        print(f"dataset refused: {exc}", file=sys.stderr)
        return 3

    model_config = v1_model_config()
    model = GCBPUModel(model_config)
    provenance = build_provenance(dataset, model_config)
    train_config = _config_from_args(args)

    counts = {name: len(ids) for name, ids in dataset.split.partitions.items()}
    report = {
        "schema": "galfold.canonical_training.run_config/v1",
        "dataset_root": str(args.dataset),
        "partition_counts": counts,
        "readable_partitions": ["train", "val"],
        "test_partition_read": False,
        "model_config": model_config.to_dict(),
        "train_config": train_config.as_dict(),
        "parameter_count": model.parameter_count(),
        "parameter_checksum": model_parameter_checksum(model),
        "provenance": provenance,
        "executed_optimizer_steps": 0,
        "mode": ("check-only" if args.check_only else
                 "dry-run" if args.dry_run else "train"),
    }
    (out / "run_config.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    print(json.dumps({"mode": report["mode"], "partition_counts": counts,
                      "parameter_count": report["parameter_count"],
                      "parameter_checksum": report["parameter_checksum"][:16],
                      "split_sha256": provenance["split_membership_sha256"][:16],
                      "repo_sha": provenance["repo_sha"]}, indent=2))

    if args.check_only:
        return 0

    trainer = Trainer(model, dataset, model_config, train_config, out_dir=out)

    if args.dry_run:
        diagnostics = trainer.verify_batch(partition="train")
        (out / "dry_run.json").write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
        print(json.dumps({key: diagnostics[key] for key in
                          ("galaxy_ids", "shape", "mass", "total", "gradient_norm_total",
                           "parameters_with_gradient", "weights_unchanged", "seconds")},
                         indent=2))
        if diagnostics["parameters_without_gradient"]:
            print("warning: parameters without gradient: "
                  f"{diagnostics['parameters_without_gradient'][:5]}", file=sys.stderr)
        return 0

    if not args.authorize_optimizer_steps:
        print("refusing to train: pass --authorize-optimizer-steps to acknowledge that this "
              "performs optimizer updates (owner authorisation required), or use --dry-run "
              "for verification", file=sys.stderr)
        return 2

    print("authorised run: the training loop will perform optimizer updates", file=sys.stderr)
    try:
        result = trainer.fit(resume_from=args.resume)
    except (AuthorizationError, PipelineError) as exc:
        print(f"training refused: {exc}", file=sys.stderr)
        return 2
    summary = {
        "counters": result["counters"],
        "early_stopping": result["early_stopping"],
        "final_val": result["history"][-1].get("val") if result["history"] else None,
        "stop_requested": result["stop_requested"],
        "checkpoint": str(out / "checkpoint.pt"),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
