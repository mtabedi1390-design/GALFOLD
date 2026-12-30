#!/usr/bin/env python3
"""GeoLift-HVAE-PR held-out evaluation CLI (v2, STUDENT mode).

    python scripts/experiments/geolift_evaluate.py --ckpt runs/geolift/checkpoint_best.pt \
        --data-tier synthetic --n-galaxies 600 --split test --out eval/geolift_test.json

Writes per-galaxy rows, aggregate metrics, uncertainty calibration, geometric
baselines (projection-average, mean-field), view-count / recycling ablations
and the adaptive-field (1024^3 / 4096^3) conservation report. The data tier is
recorded in the output; synthetic_native results are never real-data results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from galfold.geolift.config import GeoLiftConfig  # noqa: E402
from galfold.geolift.data import RawCutoutDataset, SyntheticNativePopulation, dataset_info  # noqa: E402
from galfold.geolift.evaluation import evaluate_dataset  # noqa: E402
from galfold.geolift.model import GeoLiftHVAEPR  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-tier", choices=["synthetic", "cutout"], default="synthetic")
    ap.add_argument("--root", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-galaxies", type=int, default=600)
    ap.add_argument("--n-views", type=int, default=3)
    ap.add_argument("--random-cameras", action="store_true")
    ap.add_argument("--max-galaxies", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GeoLiftConfig(**{k: v for k, v in ck["config"].items() if k in GeoLiftConfig().__dict__})
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": args.n_views}).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    if args.random_cameras:
        model.image_half_extent = cfg.half_extent * 3 ** 0.5
    if args.data_tier == "cutout":
        ds = RawCutoutDataset(args.root, split=args.split, target_grid=cfg.target_grid, image_size=cfg.image_size, seed=cfg.seed)
    else:
        ds = SyntheticNativePopulation(n_galaxies=args.n_galaxies, split=args.split, target_grid=cfg.target_grid,
                                       image_size=cfg.image_size, n_views=args.n_views, seed=cfg.seed,
                                       random_cameras=args.random_cameras)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, collate_fn=_collate)
    rep = evaluate_dataset(model, loader, device=device, half_extent=cfg.half_extent, max_galaxies=args.max_galaxies,
                           with_ablation=True, train_volumes=None)
    rep["dataset_info"] = dataset_info(ds); rep["checkpoint_epoch"] = ck.get("epoch"); rep["checkpoint_steps"] = ck.get("step")
    rep["evidence"] = "STUDENT-mode held-out evaluation; synthetic_native tier is NOT real data"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep["aggregate"], default=float))
    return 0


def _collate(samples):
    from galfold.geolift.data import batch_collate
    return batch_collate(samples)


if __name__ == "__main__":
    raise SystemExit(main())
