#!/usr/bin/env python3
"""M1.6 CPU-scale synthetic experiment: multi-view cVAE reconstruction.

What this measures (and what it does not):

- SOFTWARE VERIFICATION only touches the test suite; this script produces
  SYNTHETIC RECONSTRUCTION evidence on held-out synthetic systems:
  prior-only (deployable) vs posterior-assisted (target-summary) metrics,
  a train-mean baseline, observation-noise and missing-view sensitivity,
  and the exact projection-null-space ambiguity floor.
- It does NOT evaluate on TNG50 or DR2 data, does NOT establish
  population-level generalisation, and makes no calibration claim
  (sample spread is reported descriptively).
- Quantities: inputs are synthetic observations of surface mass density;
  targets are intrinsic mass volumes in declared arbitrary units (a.u.).

Output: <out>/m1_6_results.json + <out>/checkpoint.pt (both untracked).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

try:
    import torch
except ImportError:
    sys.exit("torch is required: pip install torch (galfold[torch])")

from galfold.evaluation import (  # noqa: E402
    evaluate_null_space,
    evaluate_systems,
    mean_predictor_baseline,
    prepare_tensors,
)
from galfold.models.multiview_cvae3d import (  # noqa: E402
    MultiviewCVAE3D,
    MultiviewConfig,
)
from galfold.synthetic import (  # noqa: E402
    SYNTHETIC_UNITS,
    build_dataset,
    input_features,
    split_ids,
)
from galfold.training import (  # noqa: E402
    TrainConfig,
    environment_metadata,
    save_checkpoint,
    train_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True,
                   help="output directory for results JSON + checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--n-systems", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--beta-kl", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--w-proj", type=float, default=0.5)
    p.add_argument("--view-dropout", type=float, default=0.1)
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--noise-frac", type=float, default=0.05)
    p.add_argument("--i0", type=float, default=1.0)
    p.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    return p.parse_args()


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).strip()
    except Exception:
        return "unknown"


def sensitivity_evaluation(model, dataset, splits, i0, n_samples, seed):
    """Prior-only robustness: clean-ish vs added noise vs missing views."""
    tensors = prepare_tensors(dataset, {"test": splits["test"]}, i0=i0)
    out = {}
    base = evaluate_systems(model, tensors["test"], mode="prior_only",
                            n_samples=n_samples, seed=seed)
    out["test_prior_only"] = base

    # (a) extra observation noise at evaluation time (fresh draw, seeded)
    rng = np.random.default_rng(seed + 1)
    ids = splits["test"]
    imgs_full = dataset["images"].copy()      # keep full-length axis 0
    test_imgs = imgs_full[ids]
    scale = 0.3 * test_imgs.mean(axis=(1, 2, 3), keepdims=True)
    imgs_full[ids] = test_imgs + rng.normal(size=test_imgs.shape) * scale
    ds_noisy = dict(dataset)
    ds_noisy["images"] = imgs_full
    t_noisy = prepare_tensors(ds_noisy, {"test": ids}, i0=i0)
    out["test_prior_only_extra_noise_30pct"] = evaluate_systems(
        model, t_noisy["test"], mode="prior_only", n_samples=n_samples,
        seed=seed + 2,
    )

    # (b) only the first view present (incomplete observation)
    t_masked = prepare_tensors(dataset, {"test": ids}, i0=i0)
    t_masked["test"]["view_mask"][:, 1:] = 0.0
    out["test_prior_only_first_view_only"] = evaluate_systems(
        model, t_masked["test"], mode="prior_only", n_samples=n_samples,
        seed=seed + 3,
    )
    return out


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    print(f"[1/5] building synthetic dataset: n={args.n_systems} "
          f"D={args.grid} seed={args.seed}", flush=True)
    dataset = build_dataset(n_systems=args.n_systems, D=args.grid,
                            seed=args.seed, noise_frac=args.noise_frac)
    splits = split_ids(dataset["system_ids"], seed=1)

    print("[2/5] training multiview cVAE (CPU)", flush=True)
    model_cfg = MultiviewConfig(
        out_vox=args.grid, decoder_coarse=8 if args.grid % 8 == 0 else 4,
        latent=16, feat_dim=64, encoder_channels=(32, 64),
        decoder_base=8, head_hidden=128, seed=args.seed,
    )
    train_cfg = TrainConfig(
        seed=args.seed, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, beta_kl=args.beta_kl, kl_warmup_steps=args.warmup,
        w_proj=args.w_proj, view_dropout_p=args.view_dropout,
        log_every=args.log_every, i0=args.i0, dtype="float32", device="cpu",
        scheduler=args.scheduler,
    )
    model = MultiviewCVAE3D(model_cfg)
    train_result = train_model(model, dataset, splits, train_cfg,
                               out_dir=args.out)

    print("[3/5] evaluating held-out test systems", flush=True)
    tensors = prepare_tensors(dataset, splits, i0=args.i0)
    sens = sensitivity_evaluation(model, dataset, splits, args.i0,
                                 args.n_samples, args.seed + 500)
    posterior = evaluate_systems(model, tensors["test"],
                                 mode="posterior_assisted",
                                 n_samples=1, seed=args.seed + 600)
    baseline = mean_predictor_baseline(tensors["train"], tensors["test"])

    print("[4/5] null-space (non-identifiability) demonstration", flush=True)
    null_space = evaluate_null_space(model, tensors["test"], axis="z",
                                     seed=args.seed + 700, max_systems=8)

    print("[5/5] writing results", flush=True)
    history = train_result["history"]
    train_recs = [h for h in history if h["split"] == "train"]
    val_recs = [h for h in history if h["split"] == "val"]

    results = {
        "experiment": "m1_6_torch_multiview_synthetic",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_rev": git_rev(),
        "evidence_class": (
            "synthetic_reconstruction (held-out synthetic systems); "
            "NOT real-data validation; NOT population generalisation"
        ),
        "units": SYNTHETIC_UNITS,
        "environment": environment_metadata(),
        "dataset": {
            "n_systems": args.n_systems,
            "grid": args.grid,
            "seed": args.seed,
            "noise_frac": args.noise_frac,
            "splits": {k: len(v) for k, v in splits.items()},
            "families": sorted(set(dataset["families"].tolist())),
        },
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "training": {
            "n_train_records": len(train_recs),
            "first_train": train_recs[0] if train_recs else None,
            "last_train": train_recs[-1] if train_recs else None,
            "best_val": train_result["best_val"],
            "wall_time_s": time.time() - t_start,
        },
        "test_results": {
            "prior_only": sens["test_prior_only"],
            "posterior_assisted": posterior,
            "mean_predictor_baseline": baseline,
            "prior_only_extra_noise_30pct":
                sens["test_prior_only_extra_noise_30pct"],
            "prior_only_first_view_only":
                sens["test_prior_only_first_view_only"],
        },
        "null_space": null_space,
        "claims_not_made": [
            "no calibration/coverage claim (no calibration experiment)",
            "no claim about TNG50/DR2 real data (absent in this environment)",
            "no population-level claim (synthetic systems only)",
            "posterior_assisted numbers are NOT image-only performance",
        ],
        "val_history_tail": val_recs[-4:],
    }
    out_json = os.path.join(args.out, "m1_6_results.json")
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    # console summary
    tv_p = results["test_results"]["prior_only"]["metrics"]["tv"]
    tv_b = results["test_results"]["mean_predictor_baseline"]["metrics"]["tv"]
    tv_post = posterior["metrics"]["tv"]
    tv_n = results["test_results"]["prior_only_extra_noise_30pct"][
        "metrics"]["tv"]
    tv_1v = results["test_results"]["prior_only_first_view_only"][
        "metrics"]["tv"]
    print("\n=== M1.6 synthetic summary (test split) ===")
    print(f"  prior-only TV            : {tv_p:.4f}")
    print(f"  posterior-assisted TV    : {tv_post:.4f}  (target summary used)")
    print(f"  mean-predictor baseline  : {tv_b:.4f}")
    print(f"  prior +30% noise TV      : {tv_n:.4f}")
    print(f"  prior first-view-only TV : {tv_1v:.4f}")
    print(f"  null-space floor (mean)  : "
          f"{null_space['mean_irreducible_floor']:.4f} "
          f"(model max TV {null_space['mean_model_max_tv']:.4f})")
    print(f"  wall time                : {time.time() - t_start:.1f} s")
    print(f"  results: {out_json}")


if __name__ == "__main__":
    main()
