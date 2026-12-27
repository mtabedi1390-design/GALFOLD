"""Aggregate several R1 comparison runs (one per seed) into a summary.

Reports mean and spread across seeds for the baseline and both variants, so a
claim about R1 improving 3D reconstruction is never based on one run.

    python scripts/experiments/aggregate_r1_runs.py runs/r1_compare_seed*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = (
    "tv_mean",
    "projection_mse_clean_mean",
    "observation_loss",
    "enclosed_mass_l1_mean",
    "half_mass_radius_rel_err_mean",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    per_seed = []
    for path in args.runs:
        payload = json.loads(Path(path).read_text())
        entry = payload["evaluation"][args.split]
        record = {"path": path}
        record["baseline"] = entry["baseline"]["final"]
        for name in ("r1_1", "r1_2"):
            record[name] = entry[name]["final"]
        per_seed.append(record)
    if not per_seed:
        raise SystemExit("no runs given")

    summary = {"split": args.split, "n_seeds": len(per_seed), "metrics": {}}
    for variant in ("baseline", "r1_1", "r1_2"):
        summary["metrics"][variant] = {}
        for metric in METRICS:
            values = [r[variant][metric] for r in per_seed]
            summary["metrics"][variant][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "per_seed": values,
            }
    summary["delta_vs_baseline"] = {}
    for variant in ("r1_1", "r1_2"):
        summary["delta_vs_baseline"][variant] = {
            metric: {
                "mean": summary["metrics"][variant][metric]["mean"]
                - summary["metrics"]["baseline"][metric]["mean"],
                "relative": (
                    (summary["metrics"][variant][metric]["mean"]
                     - summary["metrics"]["baseline"][metric]["mean"])
                    / summary["metrics"]["baseline"][metric]["mean"]
                ),
            }
            for metric in METRICS
        }
    summary["improves_in_every_seed"] = {
        variant: all(
            r[variant]["tv_mean"] < r["baseline"]["tv_mean"] for r in per_seed
        )
        for variant in ("r1_1", "r1_2")
    }

    print(f"split={args.split} seeds={len(per_seed)}")
    print(f"{'variant':>10} {'TV':>18} {'proj_mse':>18} {'enclosed_l1':>18}")
    for variant in ("baseline", "r1_1", "r1_2"):
        cells = []
        for metric in ("tv_mean", "projection_mse_clean_mean", "enclosed_mass_l1_mean"):
            m = summary["metrics"][variant][metric]
            cells.append(f"{m['mean']:.4f}+-{m['std']:.4f}")
        print(f"{variant:>10} " + " ".join(f"{c:>18}" for c in cells))
    for variant, flag in summary["improves_in_every_seed"].items():
        delta = summary["delta_vs_baseline"][variant]["tv_mean"]
        print(
            f"{variant}: TV delta {delta['mean']:+.4f} "
            f"({100 * delta['relative']:+.1f}%), better in every seed: {flag}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
