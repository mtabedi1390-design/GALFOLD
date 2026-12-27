"""Acquire a scientifically defensible multi-galaxy DR2 + PartType4 cohort.

Subhalo 503987 is a *pairing test*, not a training set: it proves that one DR2
atlas and its matching TNG50-1 snapshot-99 PartType4 cutout can be fetched,
authenticated, verified and paired. This script builds the actual cohort on top
of that verified path.

Selection
---------
The authoritative DR2 catalogue (``cohort.CATALOGUE_URL``) is fetched and read
with ``cohort.parse_catalogue``. Galaxies are ranked by catalogue stellar mass
and the top ``--count`` are taken, because low-mass systems are poorly resolved
at the DR2 map resolution and would add noise rather than information. The
selection is deterministic, so re-running the same command reproduces the same
cohort.

Storage is checked *before* any download: ``cohort.storage_projection`` is
compared with ``--max-gb`` and the run refuses rather than filling the runner.

Splits are galaxy-level and assigned by a stable hash of the subhalo id, never
by map or view. One galaxy contributes all of its views to exactly one split, so
no galaxy can leak across the train/validation/test boundary. If the hash leaves
a split empty, the boundary galaxies are reassigned explicitly and the
manifest records that this happened.

Credential handling matches ``acquire_pair.py``: ``TNG_API_KEY`` from the
environment only, used solely as the ``api-key`` header, never printed, stored,
hashed into the manifest, or placed in a URL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "data"))

from galfold.cohort import (  # noqa: E402
    AcquisitionError,
    catalogue_provenance,
    download,
    fetch_catalogue,
    product_url,
    storage_projection,
)

from acquire_pair import probe_api, verify_atlas, verify_cutout  # noqa: E402


def assign_splits(subhalo_ids: List[int], seed: int) -> Dict[str, List[int]]:
    """Galaxy-level split, balanced by deterministic hash rank.

    Galaxies are ranked by ``sha256(seed:subhalo_id)`` and the ranked list is
    cut 70/15/15. Ranking rather than bucket-thresholding keeps small pilot
    cohorts trainable: with six galaxies a modulo bucket can leave two in train,
    while ranking always yields a usable split. Each galaxy appears in exactly
    one split, so no view of a galaxy can leak across the boundary.
    """
    ordered = sorted(subhalo_ids, key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest())
    n = len(ordered)
    if n < 3:
        return {"splits": {"train": sorted(ordered), "validation": [], "test": []}, "repairs": []}

    n_val = max(1, round(0.15 * n))
    n_test = max(1, round(0.15 * n))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train, n_val, n_test = n - 2, 1, 1

    splits = {
        "train": sorted(ordered[:n_train]),
        "validation": sorted(ordered[n_train : n_train + n_val]),
        "test": sorted(ordered[n_train + n_val :]),
    }
    repairs = [{"note": "splits are rank-based, so no empty-split repair was needed"}]
    return {"splits": splits, "repairs": repairs}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acquire a DR2 + PartType4 cohort")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--max-gb", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--select",
        choices=("stratified", "top"),
        default="stratified",
        help="stratified spans the catalogue mass range; top takes the most massive, "
             "which collapses the dynamic range to almost nothing and makes a "
             "constant predictor unbeatable.",
    )
    parser.add_argument(
        "--min-dex",
        type=float,
        default=0.5,
        help="Refuse a cohort whose stellar masses span less than this many dex.",
    )
    parser.add_argument("--out", type=Path, default=Path("cohort"))
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel galaxies. The TNG server throttles a single stream to roughly "
             "1.5 MB/s, so a few concurrent galaxies is what makes a cohort fit the job cap.",
    )
    args = parser.parse_args(argv)

    if not os.environ.get("TNG_API_KEY"):
        print("REFUSED: TNG_API_KEY is not present; nothing was requested or downloaded.", file=sys.stderr)
        return 2

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    try:
        catalogue = fetch_catalogue(out / "catalogue.txt")
    except AcquisitionError as exc:
        print(f"VERIFY FAILED: {exc}", file=sys.stderr)
        (out / "cohort_manifest.json").write_text(
            json.dumps(
                {"schema": "galfold.tng_cohort_manifest/v1", "status": "catalogue_failed",
                 "error": str(exc), "requested": {"count": args.count}},
                indent=2, sort_keys=True,
            )
        )
        return 3
    if not catalogue:
        print("VERIFY FAILED: the catalogue parsed to zero galaxies", file=sys.stderr)
        return 3

    ranked = sorted(catalogue, key=lambda row: row["stellar_mass"], reverse=True)
    if args.select == "top":
        selected = ranked[: args.count]
    else:
        # Even spacing across the ranked catalogue gives a real dynamic range.
        if len(ranked) <= args.count:
            selected = ranked
        else:
            positions = np.linspace(0, len(ranked) - 1, args.count).round().astype(int)
            selected = [ranked[int(pos)] for pos in positions]
    ids = [int(row["subhalo_id"]) for row in selected]

    masses = [row["stellar_mass"] for row in selected if row["stellar_mass"] > 0]
    log_masses = np.log10(np.asarray(masses, dtype=float)) if masses else np.array([0.0])
    dynamic_range = float(log_masses.max() - log_masses.min()) if log_masses.size else 0.0
    print(f"selection={args.select} mass dynamic range: {dynamic_range:.3f} dex")
    if args.select != "top" and dynamic_range < args.min_dex:
        print(
            f"REFUSED: the selected cohort spans only {dynamic_range:.3f} dex, below the "
            f"{args.min_dex} dex floor; a constant predictor would dominate and any mass "
            "recovery metric would be meaningless.",
            file=sys.stderr,
        )
        (out / "cohort_manifest.json").write_text(json.dumps(
            {"schema": "galfold.tng_cohort_manifest/v1", "status": "insufficient_mass_range",
             "dynamic_range_dex": dynamic_range, "min_dex": args.min_dex,
             "requested": {"count": args.count, "select": args.select}}, indent=2, sort_keys=True))
        return 2

    projection = storage_projection(len(ids))
    print(f"catalogue galaxies: {len(catalogue)}")
    print(f"selected {len(ids)} most massive: {ids}")
    print(f"projected storage: {projection['total_gb']:.2f} GB (cap {args.max_gb} GB)")
    if projection["total_gb"] > args.max_gb:
        print(
            f"REFUSED: the requested cohort needs {projection['total_gb']:.2f} GB, above the "
            f"{args.max_gb} GB cap. Lower --count rather than risking a truncated run.",
            file=sys.stderr,
        )
        return 2

    lock = threading.Lock()
    records: Dict[str, Any] = {}
    failures: List[Dict[str, Any]] = []

    def acquire_one(row: Dict[str, float]) -> Dict[str, Any]:
        sid = int(row["subhalo_id"])
        galaxy_dir = out / str(sid)
        galaxy_dir.mkdir(parents=True, exist_ok=True)
        probe = probe_api(sid, os.environ["TNG_API_KEY"])
        paths = {
            "atlas": galaxy_dir / f"skirt_atlas2_{sid}.tar.gz",
            "cutout": galaxy_dir / f"cutout_{sid}.hdf5",
        }
        products = {}
        for kind, dest in paths.items():
            record = download(product_url(sid, kind), dest)
            record["url"] = product_url(sid, kind)
            products[kind] = record
        atlas_check = verify_atlas(paths["atlas"])
        cutout_check = verify_cutout(paths["cutout"])
        api_mass = probe["fields"].get("mass_stars")
        ratio = None
        if api_mass:
            ratio = float(cutout_check["mass_sum_code"]) / float(api_mass)
            if not 0.5 <= ratio <= 2.0:
                raise SystemExit(f"VERIFY FAILED: cutout mass is {ratio:.3f}x the API mass_stars")
        return {
            "subhalo_id": sid,
            "catalogue": row,
            "api_probe": probe,
            "identity_matched": probe["fields"].get("id") == sid,
            "products": products,
            "verification": {
                "atlas": atlas_check,
                "cutout": cutout_check,
                "mass_ratio_cutout_over_api": ratio,
            },
        }

    print(f"acquiring {len(selected)} galaxies with {args.workers} worker(s)")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(acquire_one, row): int(row["subhalo_id"]) for row in selected}
        for future in as_completed(futures):
            sid = futures[future]
            try:
                record = future.result()
                with lock:
                    records[str(sid)] = record
                ratio = record["verification"]["mass_ratio_cutout_over_api"]
                print(f"OK {sid}: cutout/API mass {ratio:.6f}, "
                      f"{record['verification']['cutout']['n_particles']} particles, "
                      f"BUNIT {record['verification']['atlas']['first_image_header'].get('BUNIT')}")
            except BaseException as exc:  # noqa: BLE001 - recorded, and reported loudly
                if isinstance(exc, KeyboardInterrupt):
                    raise
                with lock:
                    failures.append({"subhalo_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED {sid}: {exc}", file=sys.stderr)

    if not records:
        print("VERIFY FAILED: no galaxy in the cohort verified", file=sys.stderr)
        (out / "cohort_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "galfold.tng_cohort_manifest/v1",
                    "status": "no_galaxy_verified",
                    "requested": {"count": args.count, "max_gb": args.max_gb, "seed": args.seed,
                                  "workers": args.workers},
                    "catalogue_galaxies": len(catalogue),
                    "selected": ids,
                    "failures": failures,
                    "credential": {"name": "TNG_API_KEY", "present": True, "value_recorded": False},
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 3

    split_info = assign_splits([int(s) for s in records], args.seed)
    used_bytes = sum(
        int(product["bytes"])
        for record in records.values()
        for product in record["products"].values()
    )
    manifest = {
        "schema": "galfold.tng_cohort_manifest/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "simulation": "TNG50-1",
        "snapshot": 99,
        "catalogue": {
            **catalogue_provenance(out / "catalogue.txt"),
            "galaxies_in_catalogue": len(catalogue),
            "selection": f"{args.select} selection, deterministic",
            "mass_dynamic_range_dex": dynamic_range,
            "min_dex_floor": args.min_dex,
        },
        "requested": {"count": args.count, "max_gb": args.max_gb, "seed": args.seed,
                      "workers": args.workers},
        "acquired": {
            "n_galaxies": len(records),
            "subhalo_ids": sorted(int(s) for s in records),
            "storage_bytes": used_bytes,
            "storage_gb": used_bytes / 1e9,
        },
        "failures": failures,
        "splits": split_info["splits"],
        "split_repairs": split_info["repairs"],
        "split_policy": "galaxy-level; a galaxy contributes all views to exactly one split",
        "galaxies": records,
        "credential": {"name": "TNG_API_KEY", "present": True, "value_recorded": False},
        "units": {
            "parttype4_masses": "1e10 Msun / h (TNG code units)",
            "parttype4_coordinates": "ckpc / h (TNG code units)",
            "dr2_products": "SKIRT broadband intensity, MJy/sr - intensity, NOT mass",
        },
        "limits": (
            "Pilot cohort, not the full DR2 sample. Selection by mass biases the "
            "population; no population-level claim may be made from it."
        ),
    }
    (out / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (out / "splits.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "policy": "galaxy-level",
                "splits": split_info["splits"],
                "repairs": split_info["repairs"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    print(
        f"cohort written: {len(records)} galaxies, {used_bytes / 1e9:.2f} GB, "
        f"splits train={len(split_info['splits']['train'])} "
        f"val={len(split_info['splits']['validation'])} "
        f"test={len(split_info['splits']['test'])}"
    )
    return 0 if not failures else 4


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcquisitionError as exc:
        print(f"ACQUISITION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(3)
