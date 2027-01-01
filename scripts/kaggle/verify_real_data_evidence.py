"""Fail-closed evidence gate for a real-data GeoLift training run on the dedicated kernel.

The workflow downloads the kernel's ``runtime_report.json`` and hands it here.
A run is accepted only when the report proves every claim the mission makes:

  * data tier is ``tng50_raw_cutout`` (intrinsic stellar particles; never synthetic);
  * the direct TNG acquisition requested and acquired exactly ``--cohort-size``
    galaxies with zero unfilled slots and a passed validation, and the content
    declaration certifies intrinsic stellar-particle catalogs only;
  * every canonical catalog was SHA-256 verified against the manifest;
  * splits are exactly ``round(0.8 n) / round(0.1 n) / remainder`` with zero
    galaxy-identity overlap;
  * at least one full epoch of optimiser steps ran, every counted gradient was
    finite (non-finite steps are reported, not hidden), the final training loss
    is finite, and the model's parameter count (total and per module) is recorded;
  * the best checkpoint reloads strictly;
  * the held-out evaluation covered the entire test split.

Usage: verify_real_data_evidence.py --report RUNTIME_REPORT --cohort-size N [--min-epochs 1]
Exit codes: 0 accepted, 1 rejected (reasons printed), 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List


def expected_split(n: int) -> Dict[str, int]:
    n_train, n_val = round(0.8 * n), round(0.1 * n)
    return {"train": n_train, "validation": n_val, "test": n - n_train - n_val}


def verify(report: Dict[str, Any], cohort_size: int, min_epochs: int = 1) -> Dict[str, Any]:
    problems: List[str] = []
    train = report.get("geolift_train") or {}
    acquire = train.get("direct_tng_acquisition") or {}
    pre = train.get("pretrain_validation") or {}
    cohort = pre.get("cohort_manifest_validation") or {}
    n = int(cohort_size)
    want = expected_split(n)

    if train.get("data_tier") != "tng50_raw_cutout":
        problems.append(f"data_tier={train.get('data_tier')!r}")
    if acquire.get("requested") != n or acquire.get("acquired") != n:
        problems.append(f"direct acquisition counts requested={acquire.get('requested')} acquired={acquire.get('acquired')}")
    if acquire.get("failed") != 0 or acquire.get("validation_passed") is not True:
        problems.append(f"direct acquisition validation failed: failed={acquire.get('failed')} passed={acquire.get('validation_passed')}")
    if (acquire.get("content_declaration") or {}).get("content_class") != "intrinsic_stellar_particle_catalogs":
        problems.append("content declaration does not certify intrinsic stellar particle catalogs")
    if (acquire.get("genuine_star_filter")) != "GFM_StellarFormationTime>0":
        problems.append(f"genuine-star filter not recorded: {acquire.get('genuine_star_filter')!r}")
    if cohort.get("sha256_verified") != n or cohort.get("dataset_validation_passed") is not True:
        problems.append(f"cohort manifest verification failed: {cohort}")

    splits = train.get("splits") or {}
    sizes = {k: ((v or {}).get("n")) for k, v in splits.items()}
    if sizes != want:
        problems.append(f"split sizes {sizes} != train/validation/test {want['train']}/{want['validation']}/{want['test']}")
    for k, v in splits.items():
        if ((v or {}).get("leak") or {}).get("overlap") != 0:
            problems.append(f"galaxy-identity leakage across splits reported by {k}: {(v or {}).get('leak')}")

    steps = train.get("steps")
    calib = train.get("budget_calibration") or {}
    spe = calib.get("steps_per_epoch")
    if not isinstance(steps, int) or steps < 1:
        problems.append(f"training steps missing/zero: {steps!r}")
    elif isinstance(spe, int) and steps < min_epochs * spe:
        problems.append(f"only {steps} steps < {min_epochs} full epoch(s) of {spe} steps")
    params = train.get("params")
    if not isinstance(params, int) or params <= 0 or not train.get("params_per_module"):
        problems.append(f"model parameter count missing: {params!r}")
    finite_steps = train.get("grad_finite_steps")
    if not isinstance(finite_steps, int) or finite_steps < 1:
        problems.append("no finite-gradient optimiser step recorded")
    final_loss = (train.get("loss_curves") or {}).get("final_train_loss")
    if not isinstance(final_loss, (int, float)) or not math.isfinite(final_loss):
        problems.append(f"final training loss not finite: {final_loss!r}")
    ck = (train.get("checkpoint_verification") or {}).get("best") or {}
    if ck.get("loads_strictly") is not True:
        problems.append(f"best checkpoint does not reload strictly: {ck}")
    if train.get("eval_n_galaxies") != want["test"]:
        problems.append(f"held-out evaluation covered {train.get('eval_n_galaxies')} galaxies, expected the full test split {want['test']}")
    if not train.get("gpu") and report.get("gpus"):
        problems.append("GPU model not recorded for the training run")

    evidence = {
        "data_tier": train.get("data_tier"),
        "acquired": acquire.get("acquired"), "substitutions": acquire.get("substitutions"),
        "candidates_rejected": acquire.get("candidates_rejected"),
        "genuine_stars_total": acquire.get("genuine_stars_total"),
        "wind_phase_excluded_total": acquire.get("wind_phase_excluded_total"),
        "workers": acquire.get("workers"), "request_interval_s": (report.get("run_config") or {}).get("request_interval_s"),
        "acquisition_elapsed_s": acquire.get("elapsed_s"),
        "storage_dtype": acquire.get("storage_dtype"), "storage_bytes": acquire.get("storage_bytes"),
        "sha256_verified": cohort.get("sha256_verified"),
        "splits": sizes,
        "training_steps": steps, "epochs_requested": train.get("epochs_requested"),
        "epochs_done": train.get("epochs_done"), "params": params,
        "params_per_module": train.get("params_per_module"),
        "gpu": train.get("gpu"), "gpu_mem_max_mb": train.get("gpu_mem_max_mb"),
        "wall_s": train.get("wall_s"), "training_wall_s_incl_eval": train.get("training_wall_s_incl_eval"),
        "grad_finite_steps": finite_steps, "grad_nonfinite_skipped": train.get("grad_nonfinite_skipped"),
        "loss_curves": train.get("loss_curves"),
        "budget_calibration": {k: v for k, v in calib.items() if k != "step_wall_s_all"},
        "eval_aggregate": train.get("eval_aggregate"),
        "eval_baselines_and_ablations": train.get("eval_baselines_and_ablations"),
        "checkpoint_sha256": train.get("checkpoint_sha256"),
    }
    return {"passed": not problems, "problems": problems, "evidence": evidence}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--cohort-size", required=True, type=int)
    ap.add_argument("--min-epochs", type=int, default=1,
                    help="minimum number of full epochs of optimiser steps the run must contain")
    args = ap.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read report: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    result = verify(report, args.cohort_size, args.min_epochs)
    print(json.dumps(result, indent=2, default=str))
    if not result["passed"]:
        print("Real-data training evidence rejected: " + "; ".join(result["problems"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
