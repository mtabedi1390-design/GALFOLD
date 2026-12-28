"""GeoLift-HVAE-PR training CLI (staged, loss-decomposed, JSONL-logged).

Variants (src/galfold/geolift/config.py):
- ``smoke``     — seconds-scale CPU sanity run (tiny grids)
- ``cpu_small`` — hours-bounded CPU run on the retained npz cohort
- ``kaggle_gpu``— GPU preset for the Kaggle runner (unexecuted here; the
  runtime evidence class is recorded by the kernel, never assumed)

Examples:
    python scripts/experiments/geolift_train.py --variant smoke \
        --root tng_data/processed --out runs/geolift_smoke
    python scripts/experiments/geolift_train.py --variant cpu_small \
        --root tng_data/processed --out runs/geolift_cpu --epochs 6
    python scripts/experiments/geolift_train.py --variant cpu_small \
        --root tng_data/processed --out runs/geolift_cpu --resume

Outputs under ``--out``: ``events.jsonl`` (train_start/step/epoch records),
``checkpoint.pt`` (model+optimizer-state-free snapshot + config + history),
``summary.json`` (final per-epoch losses, split sizes, leak report).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from galfold.geolift.config import GeoLiftConfig, cpu_small, kaggle_gpu, \
    smoke_config  # noqa: E402
from galfold.geolift.model import GeoLiftHVAEPR  # noqa: E402
from galfold.geolift.training import GeoLiftTrainer  # noqa: E402

VARIANTS = {"smoke": smoke_config, "cpu_small": cpu_small,
            "kaggle_gpu": kaggle_gpu}


def default_root() -> str:
    env = os.environ.get("GALFOLD_NPZ_ROOT", "").strip()
    if env:
        return env
    for cand in ("tng_data/processed", "/home/z/my-project/tng_data/processed",
                 "/kaggle/input"):
        if Path(cand).is_dir() and list(Path(cand).glob("*.npz")):
            return cand
    return "tng_data/processed"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="cpu_small")
    p.add_argument("--root", default=default_root(),
                   help="directory containing the verified npz cohort")
    p.add_argument("--out", default=None, help="run directory (default runs/<variant>)")
    p.add_argument("--epochs", type=int, default=None,
                   help="override the preset epoch count")
    p.add_argument("--max-files", type=int, default=None,
                   help="override the preset file cap (0 = all)")
    p.add_argument("--device", default=None, help="override the preset device")
    p.add_argument("--resume", action="store_true",
                   help="load checkpoint.pt from --out before training")
    p.add_argument("--no-teacher", action="store_true",
                   help="disable the Teacher-assisted path (pure STUDENT mode)")
    args = p.parse_args(argv)

    cfg: GeoLiftConfig = VARIANTS[args.variant]()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_files is not None:
        cfg.max_files = args.max_files
    if args.device:
        cfg.device = args.device
    if args.no_teacher:
        cfg.use_teacher = False

    out = Path(args.out) if args.out else REPO_ROOT / "runs" / f"geolift_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)

    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    if args.resume:
        ck = out / "checkpoint.pt"
        if not ck.is_file():
            raise SystemExit(f"--resume requested but {ck} does not exist")
        loaded = GeoLiftTrainer.load_checkpoint(model, ck)
        print(f"resumed from {ck} (epochs_done={loaded['epochs_done']}, "
              f"steps={loaded['steps']})")

    trainer = GeoLiftTrainer(model, args.root, cfg, str(out),
                             device=cfg.device)
    history = trainer.train(epochs=cfg.epochs, quiet=False)

    train_start = None
    for line in (out / "events.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("event") == "train_start":
            train_start = rec
            break
    summary = {
        "variant": args.variant,
        "root": str(args.root),
        "out": str(out),
        "epochs": cfg.epochs,
        "final_epoch": {k: v[-1] for k, v in history.items()
                         if isinstance(v, list) and v},
        "train_start": {k: train_start.get(k)
                         for k in ("n_train", "split_sizes", "leak",
                                    "convention_err_max")} if train_start else None,
        "config": cfg.__dict__,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["final_epoch"], indent=2))
    print(f"GEOLIFT_TRAIN_DONE={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
