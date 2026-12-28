"""GeoLift-HVAE-PR evaluation CLI (Student-inference, per-galaxy tables).

Loads a trained checkpoint (produced by geolift_train.py), rebuilds the
model from its recorded config, runs STUDENT-only inference over the held-out
``--split`` galaxies, and writes a mode-labelled JSON:

    {"mode": "student", "split": "test", "ckpt": ..., "per_galaxy": [...],
     "aggregate": {"mean_tv": ..., "mean_mass_rel_err": ..., ...},
     "ids": [...]}

No Particle Teacher object exists on this path; HDF5 is never opened.

Example:
    python scripts/experiments/geolift_evaluate.py \
        --ckpt runs/geolift_cpu/checkpoint.pt --root tng_data/processed \
        --split test --out eval/geolift_cpu_test.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from galfold.geolift.data import make_dataloaders  # noqa: E402
from galfold.geolift.evaluation import evaluate_dataset  # noqa: E402
from galfold.geolift.model import GeoLiftHVAEPR  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint.pt from geolift_train.py")
    p.add_argument("--root", required=True,
                   help="directory containing the verified npz cohort")
    p.add_argument("--split", default="test",
                   choices=("train", "validation", "test"))
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--max-galaxies", type=int, default=0,
                   help="evaluate at most N galaxies (0 = all)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args(argv)

    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model_kw = {k: v for k, v in ckpt["config"].items()
                if k in ("image_size", "grid", "width", "latent_channels",
                          "coarse", "fine", "target_grid", "half_extent",
                          "recycling_iterations", "pair_layers", "n_bands",
                          "feedback_channels")}
    model = GeoLiftHVAEPR(**model_kw)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()

    loaders, info = make_dataloaders(args.root, batch_size=args.batch_size,
                                      seed=ckpt["config"].get("seed", 20261228),
                                      max_files=ckpt["config"].get("max_files", 0) or None)
    result = evaluate_dataset(model, loaders[args.split], device=args.device,
                               half_extent=ckpt["config"].get("half_extent", 16.13),
                               max_galaxies=args.max_galaxies)
    result.update({
        "mode": "student",
        "split": args.split,
        "ckpt": str(args.ckpt),
        "epochs_done": ckpt.get("epochs_done"),
        "steps": ckpt.get("steps"),
        "dataset_info": info,
        "n_galaxies": len(result["per_galaxy"]),
    })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["aggregate"], indent=2))
    print(f"GEOLIFT_EVAL_DONE={out} ({result['n_galaxies']} galaxies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
