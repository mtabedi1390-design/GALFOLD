"""Controlled comparison: M1.6 baseline vs R1 with 1 and 2 iterations.

Everything is CPU-only and local. The script trains one M1.6 initialiser on
the training split, freezes it, then trains two refiners with an identical
budget and identical data (the only difference is the number of shared-weight
iterations), and evaluates all three on the same held-out systems.

"Baseline" is exactly iteration 0 of R1: the same frozen initialiser, the
same prior-only deterministic inference. Any difference between baseline and
R1 is therefore attributable to the refiner, not to a different backbone, a
different split, or a different sampling convention.

Usage
-----
    python scripts/experiments/run_r1_comparison.py --n-systems 60 --out runs/r1_compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from galfold.models.iprr import IPRRConfig, IPRRModel, r1_parameter_counts  # noqa: E402
from galfold.models.multiview_cvae3d import MultiviewCVAE3D, MultiviewConfig  # noqa: E402
from galfold.r1_evaluation import evaluate_r1  # noqa: E402
from galfold.r1_training import (  # noqa: E402
    R1TrainConfig,
    prepare_r1_tensors,
    train_refiner,
)
from galfold.refine import AXES, MultiViewOperator  # noqa: E402
from galfold.synthetic import build_dataset, split_ids  # noqa: E402
from galfold.training import TrainConfig, train_model  # noqa: E402


def log(message: str) -> None:
    print(message, flush=True)


def build_initializer_config(out_vox: int) -> MultiviewConfig:
    return MultiviewConfig(
        out_vox=out_vox,
        decoder_coarse=max(2, out_vox // 4),
        latent=16,
        feat_dim=64,
        encoder_channels=(32, 64),
        decoder_base=8,
        head_hidden=128,
        summary_n=2,
        seed=0,
    ).validate()


def view_masks(view_mask: torch.Tensor, keep: int) -> torch.Tensor:
    mask = torch.zeros_like(view_mask)
    mask[:, :keep] = 1.0
    return mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-systems", type=int, default=60)
    parser.add_argument("--out-vox", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae-steps", type=int, default=200)
    parser.add_argument("--refiner-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-proj", type=float, default=1.0)
    parser.add_argument("--noise-sweep", type=str, default="0.15",
                        help="comma-separated noise levels for the sensitivity check")
    parser.add_argument("--out", type=str, default="runs/r1_compare.json")
    parser.add_argument("--quick", action="store_true",
                        help="tiny budget, for smoke-testing the script itself")
    args = parser.parse_args(argv)

    if args.quick:
        args.n_systems = min(args.n_systems, 16)
        args.vae_steps = min(args.vae_steps, 20)
        args.refiner_steps = min(args.refiner_steps, 15)

    started = time.monotonic()
    torch.manual_seed(args.seed)
    data = build_dataset(n_systems=args.n_systems, D=args.out_vox, seed=args.seed)
    splits = split_ids(data["system_ids"], seed=args.seed + 1)
    tensors = prepare_r1_tensors(data, splits)
    operator = MultiViewOperator(AXES, out_vox=args.out_vox, noise_fracs=(0.05, 0.05, 0.05))
    log(
        f"dataset: {args.n_systems} systems, D={args.out_vox}, "
        f"splits {[(k, len(v)) for k, v in splits.items()]}"
    )

    # ---- 1. baseline initialiser (M1.6, unchanged pathway) -----------------
    init_cfg = build_initializer_config(args.out_vox)
    initializer = MultiviewCVAE3D(init_cfg)
    train_cfg = TrainConfig(
        seed=args.seed, steps=args.vae_steps, batch_size=args.batch_size,
        lr=3e-3, i0=1.0, log_every=max(10, args.vae_steps // 4),
    )
    t0 = time.monotonic()
    trained = train_model(initializer, data, splits, train_cfg)
    vae_seconds = time.monotonic() - t0
    log(f"initialiser trained in {vae_seconds:.1f}s ({args.vae_steps} steps)")

    # ---- 2. variants --------------------------------------------------------
    variants = {}
    for iterations in (1, 2):
        torch.manual_seed(args.seed)
        # A fresh copy of the *same* trained initialiser for each variant.
        backbone = MultiviewCVAE3D(init_cfg)
        backbone.load_state_dict(initializer.state_dict())
        model = IPRRModel(
            backbone,
            IPRRConfig(iterations=iterations, channels=16, blocks=2),
            freeze_initializer=True,
        )
        t0 = time.monotonic()
        report = train_refiner(
            model, tensors["train"], operator,
            R1TrainConfig(
                steps=args.refiner_steps, batch_size=args.batch_size,
                lr=args.lr, lambda_proj=args.lambda_proj, seed=args.seed,
            ),
            sigmas=tensors["train"]["sigmas"],
            log=lambda m: log(f"  [R1-{iterations}] {m}"),
        )
        seconds = time.monotonic() - t0
        variants[f"r1_{iterations}"] = {
            "iterations": iterations,
            "train_seconds": round(seconds, 2),
            "train_report": report,
            "model": model,
        }
        log(
            f"R1-{iterations}: {seconds:.1f}s, refiner params "
            f"{model.refiner_parameter_count()}, final loss "
            f"{report['final'].get('total'):.5f}"
        )

    # ---- 3. evaluation ------------------------------------------------------
    results: dict = {
        "config": {
            "n_systems": args.n_systems,
            "out_vox": args.out_vox,
            "seed": args.seed,
            "vae_steps": args.vae_steps,
            "refiner_steps": args.refiner_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lambda_proj": args.lambda_proj,
            "precision": "fp32 (CPU)",
            "loss": "L_volume(spatial_nll) + lambda_proj * L_observation(relative MSE vs observed)",
            "inference": "prior-only, deterministic (prior mean), no target summary",
        },
        "units": {
            "tv": "total variation between normalised mass distributions, in [0, 1]",
            "projection_mse_clean": "mean((proj - clean)^2)/mean(clean^2), dimensionless",
            "observation_loss": "mean((A(X) - I)^2)/mean(I^2), dimensionless",
            "enclosed_mass_l1": "mean |cumulative mass fraction difference| over radial bins",
            "half_mass_radius_rel_err": "|r_1/2(pred) - r_1/2(true)| / r_1/2(true)",
            "mass_rel_err": "|M_pred - M_true|/M_true from the frozen mass head",
        },
        "initialiser": {
            "vae_train_seconds": round(vae_seconds, 2),
            "final_val": trained.get("best_val"),
        },
        "parameter_counts": r1_parameter_counts(
            initializer, iterations=(1, 2), channels=16, blocks=2
        ),
        "evaluation": {},
    }

    for split_name in ("val", "test"):
        split = tensors[split_name]
        families = split["families"]
        entry: dict = {}
        # Baseline == iteration 0 of any R1 variant.
        baseline_model = variants["r1_1"]["model"]
        baseline = evaluate_r1(
            baseline_model, split, operator, families=families
        )
        entry["baseline"] = {
            "final": baseline["initial"],
            "mass_rel_err_mean": baseline["mass_rel_err_mean"],
            "iterations": 0,
        }
        for name, payload in variants.items():
            model = payload["model"]
            record = evaluate_r1(model, split, operator, families=families)
            base_tv = baseline["initial"]["tv_mean"]
            base_per_system = baseline["tv_per_system_initial"]
            improved = [
                float(a) < float(b)
                for a, b in zip(record["tv_per_system"], base_per_system)
            ]
            entry[name] = {
                "iterations": record["iterations"],
                "final": record["final"],
                "delta_tv_vs_baseline": record["final"]["tv_mean"] - base_tv,
                # A mean can hide offsetting regressions; report per system.
                "tv_per_system": record["tv_per_system"],
                "systems_improved": int(sum(improved)),
                "systems_total": int(len(improved)),
                "mass_rel_err_mean": record["mass_rel_err_mean"],
                "refiner_update_mass_fraction": record["refiner_update_mass_fraction"],
            }
        results["evaluation"][split_name] = entry

    # ---- 4. sensitivity: view count and noise ------------------------------
    best = variants["r1_2"]["model"]
    test = tensors["test"]
    sensitivity: dict = {"view_count": {}, "noise": {}}
    for keep in (3, 2, 1):
        mask = view_masks(test["view_mask"], keep)
        record = evaluate_r1(
            best, test, operator, view_mask=mask, families=test["families"]
        )
        sensitivity["view_count"][str(keep)] = {
            "tv_mean": record["final"]["tv_mean"],
            "projection_mse_clean_mean": record["final"]["projection_mse_clean_mean"],
        }
    for level in [float(x) for x in args.noise_sweep.split(",") if x.strip()]:
        noisy = build_dataset(
            n_systems=args.n_systems, D=args.out_vox, seed=args.seed,
            noise_frac=level,
        )
        noisy_splits = split_ids(noisy["system_ids"], seed=args.seed + 1)
        if not np.array_equal(
            noisy_splits["test"], splits["test"]
        ):  # the split must be the same systems
            raise RuntimeError("noise sweep changed the split; not a controlled comparison")
        noisy_tensors = prepare_r1_tensors(noisy, noisy_splits)
        record = evaluate_r1(
            best, noisy_tensors["test"], operator,
            families=noisy_tensors["test"]["families"],
        )
        baseline = evaluate_r1(
            variants["r1_1"]["model"], noisy_tensors["test"], operator
        )
        sensitivity["noise"][f"{level:.2f}"] = {
            "r1_2_tv_mean": record["final"]["tv_mean"],
            "baseline_tv_mean": baseline["initial"]["tv_mean"],
            "observations_are_at_this_noise_level": True,
        }
    results["sensitivity"] = sensitivity
    results["wall_seconds"] = round(time.monotonic() - started, 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_jsonable(results), indent=2, sort_keys=True))
    log(f"\nwrote {out_path}")

    # ---- 5. summary table ---------------------------------------------------
    for split_name in ("val", "test"):
        entry = results["evaluation"][split_name]
        base_tv = entry["baseline"]["final"]["tv_mean"]
        log(f"\n[{split_name}] TV (lower is better), baseline={base_tv:.4f}, "
            f"n={entry['r1_2']['systems_total']} systems")
        for name in ("r1_1", "r1_2"):
            final = entry[name]["final"]
            log(
                f"  {name}: tv={final['tv_mean']:.4f} "
                f"({final['tv_mean'] - base_tv:+.4f}) "
                f"proj={final['projection_mse_clean_mean']:.4f} "
                f"obs={final['observation_loss']:.4f} "
                f"enclosed_l1={final['enclosed_mass_l1_mean']:.4f} "
                f"r_half_err={final['half_mass_radius_rel_err_mean']:.4f} "
                f"improved {entry[name]['systems_improved']}/"
                f"{entry[name]['systems_total']} systems"
            )
    return 0


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


if __name__ == "__main__":
    raise SystemExit(main())
