"""Merge a TNG cohort request into the base Kaggle training config.

A cohort request (``infra/tng/requests/*.json``) carries the acquisition
controls for one dispatch (``cohort_size``, ``seed``, ``acquisition_workers``
and optional overrides). The base training config
(``infra/kaggle/geolift_train_direct_tng.json``) carries everything else.
This helper produces the exact config the payload builder consumes, so one
base config serves every cohort size without editing it per request.

Validation (fail-closed, before any kernel is touched):
  * the request declares an integer ``cohort_size`` in [1, 2000];
  * ``acquisition_workers`` is an integer in [1, 8];
  * the merged config keeps ``mode == geolift_train``, ``direct_tng_acquisition``
    true, ``expect_data_tier == tng50_raw_cutout`` and a GPU;
  * the merged ``cohort_size``/``cohort_seed``/``acquisition_workers`` equal the
    request's values;
  * an optional ``expected_split`` in the request equals the exact split the
    trainer will produce for this cohort size (``split_counts``).

Usage: merge_request_config.py --base CFG --request REQ --out OUT [--commit SHA]
Exit codes: 0 ok, 1 invalid, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from galfold.splits import split_counts  # noqa: E402

REQUEST_OVERRIDES = ("cohort_size", "cohort_seed", "acquisition_workers", "request_interval_s",
                     "storage_dtype", "min_free_gib", "time_budget_s", "kernel_run_timeout_seconds",
                     "epochs", "eval_max_galaxies", "run_tests", "n_galaxies", "cache_budget_gib",
                     "budget_from_throughput", "eval_reserve_s", "kernel_reserve_s")
DATASET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]*$")


def _resume_dataset(request: dict, override: str | None) -> str | None:
    """The private Kaggle dataset holding a prior run's recovery checkpoint, if any."""
    value = (override or "").strip() or str(request.get("resume_dataset_id") or "").strip()
    if not value:
        return None
    if not DATASET_ID_RE.fullmatch(value):
        raise ValueError(f"resume_dataset_id must be an owner/slug Kaggle dataset handle, got {value!r}")
    if value.split("/")[1] == "notebooktng":
        raise ValueError("notebooktng is never a resume dataset")
    return value


def merge(base: dict, request: dict, resume_dataset: str | None = None) -> dict:
    if not isinstance(base, dict) or not isinstance(request, dict):
        raise ValueError("base config and request must be JSON objects")
    merged = dict(base)
    for key in REQUEST_OVERRIDES:
        if key in request:
            merged[key] = request[key]
    merged["cohort_size"] = int(request["cohort_size"])
    merged["cohort_seed"] = int(request.get("seed", 20261228))
    merged["acquisition_workers"] = int(request.get("acquisition_workers", 4))
    merged["n_galaxies"] = merged["cohort_size"]
    merged["mode"] = "geolift_train"
    merged["direct_tng_acquisition"] = True
    merged["expect_data_tier"] = "tng50_raw_cutout"
    dataset = _resume_dataset(request, resume_dataset)
    if dataset is not None:
        # attach exactly the resume dataset; the kernel resumes from the
        # geolift_checkpoint_last.pt it contains (never restart from zero)
        merged["dataset_sources"] = [dataset]
        merged["resume_from_attached"] = True
    if not merged.get("enable_gpu", True):
        raise ValueError("the direct TNG profile requires enable_gpu=true")
    if not 1 <= merged["cohort_size"] <= 2000:
        raise ValueError(f"cohort_size must be in [1, 2000], got {merged['cohort_size']}")
    if not 1 <= merged["acquisition_workers"] <= 8:
        raise ValueError(f"acquisition_workers must be in [1, 8], got {merged['acquisition_workers']}")
    if merged.get("storage_dtype", "float32") not in ("float32", "float64"):
        raise ValueError("storage_dtype must be float32 or float64")
    expected = request.get("expected_split")
    if expected is not None:
        actual = split_counts(merged["cohort_size"], {"train": 0.8, "validation": 0.1, "test": 0.1})
        if {k: int(v) for k, v in expected.items()} != actual:
            raise ValueError(f"expected_split {expected} differs from the exact split {actual} "
                             f"for cohort_size={merged['cohort_size']}")
        merged["expected_split"] = actual
    return merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--request", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--resume-dataset", default=None,
                    help="owner/slug of a private Kaggle dataset holding a prior run's recovery "
                         "checkpoint (overrides request.resume_dataset_id)")
    args = ap.parse_args(argv)
    try:
        base = json.loads(args.base.read_text(encoding="utf-8"))
        request = json.loads(args.request.read_text(encoding="utf-8"))
        merged = merge(base, request, resume_dataset=args.resume_dataset)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: merged.get(k) for k in ("mode", "cohort_size", "cohort_seed", "acquisition_workers",
                                                   "time_budget_s", "kernel_run_timeout_seconds", "epochs",
                                                   "storage_dtype", "expected_split", "dataset_sources",
                                                   "resume_from_attached")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
