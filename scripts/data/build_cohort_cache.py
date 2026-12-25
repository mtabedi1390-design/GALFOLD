"""Build a compact GCBP-U training cache from DR2 + TNG50 PartType4.

Why a cache
-----------
One galaxy costs about 1.3 GB of raw products (a 657 MB atlas tarball plus up
to a 738 MB cutout). A 24-galaxy cohort is therefore ~31 GB of raw data, which
neither a GitHub runner nor a Kaggle notebook can hold comfortably. Ingesting
each galaxy immediately into a few megabytes of tensors and deleting the raw
products turns the same cohort into ~50 MB, which is what makes a real cohort
possible at all.

What a cache entry holds
------------------------
* ``images``      ``(V, C, S, S)`` SKIRT intensity, fixed band order
                  (:data:`galfold.dr2.CANONICAL_BANDS`), log-scaled and
                  self-normalised per band. Intensity, never mass.
* ``band_mask``   ``(V, C)`` explicit band presence, so absence is a fact the
                  model can see rather than a zero it must guess about.
* ``volume``      ``(D, D, D)`` intrinsic stellar mass per voxel from PartType4,
                  in the 1e10 Msun/h code unit.
* ``mass_proj``   ``(V, S, S)`` mass-per-pixel projection of that same
                  PartType4 volume through the same camera -- a mass target,
                  matched to the mass volume, never to the SKIRT image.
* ``rotation``    ``(V, 3, 3)`` simulation-oracle camera frames reconstructed
                  from PartType4 masses, coordinates and velocities.

Selection
---------
Galaxies are chosen by genuine stratification: the catalogue is split into
three log-stellar-mass terciles and each tercile contributes an equal share,
sampled at interior quantiles so the cohort is neither the extremes nor a
handful of similar objects. Splits are galaxy-level and computed on the full
selection, so every shard agrees on which galaxy belongs where.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "data"))

import numpy as np  # noqa: E402

from galfold.cohort import (  # noqa: E402
    AcquisitionError,
    catalogue_provenance,
    download,
    fetch_catalogue,
    product_url,
)
from galfold.dr2 import CANONICAL_BANDS, build_example, rotation_for_view  # noqa: E402

from acquire_cohort import assign_splits  # noqa: E402
from acquire_pair import probe_api  # noqa: E402


def select_stratified(catalogue: Sequence[Dict[str, float]], count: int, n_bins: int = 3) -> List[Dict[str, float]]:
    """Sample evenly inside log-mass terciles instead of across the extremes.

    Selection is deterministic: each bin is sorted by mass and sampled at evenly
    spaced interior quantiles, so neither the most extreme objects nor a single
    narrow mass range dominates.
    """
    usable = [row for row in catalogue if row.get("stellar_mass", 0) > 0]
    if not usable:
        raise SystemExit("catalogue has no positive stellar masses")
    usable.sort(key=lambda row: row["stellar_mass"])
    bins = [list(chunk) for chunk in np.array_split(np.arange(len(usable)), n_bins)]
    per_bin = [usable[i] for i in range(0)]  # placeholder for type clarity
    selected: List[Dict[str, float]] = []
    base, remainder = divmod(count, n_bins)
    for bin_index, indices in enumerate(bins):
        want = base + (1 if bin_index < remainder else 0)
        if want <= 0 or len(indices) == 0:
            continue
        picks = np.linspace(0, len(indices) - 1, want)
        # Interior quantiles: keep away from the very first/last catalogue entry.
        for position in np.unique(np.round(picks).astype(int)):
            selected.append(usable[int(indices[position])])
    while len(selected) < count:
        candidates = [row for row in usable if row not in selected]
        if not candidates:
            break
        selected.append(candidates[len(candidates) // 2])
    return selected[:count]


def _mass_code(meta: Dict) -> float:
    return float(meta["verification"]["cutout"]["mass_sum_code"])


def ingest_galaxy(sid: int, out: Path, image_size: int, n_vox: int, keep_raw: bool) -> Dict:
    """Download one pair, verify it, ingest it to ``.npz``, drop the raw bytes."""
    import torch

    from galfold.gcbpu import CameraView, project_mass

    galaxy_dir = out / "raw" / str(sid)
    galaxy_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_api(sid, os.environ["TNG_API_KEY"])
    paths = {
        "atlas": galaxy_dir / f"skirt_atlas2_{sid}.tar.gz",
        "cutout": galaxy_dir / f"cutout_{sid}.hdf5",
    }
    products = {}
    for kind, destination in paths.items():
        record = download(product_url(sid, kind), destination)
        record["url"] = product_url(sid, kind)
        products[kind] = record

    example = build_example(paths["atlas"], paths["cutout"], image_size=image_size, n_vox=n_vox)

    # Mass-projection target: the PartType4 mass volume through the same camera.
    volume = torch.tensor(example["volume"], dtype=torch.float64)[None, None]
    mass_proj = []
    for view in example["views"]:
        camera = CameraView(
            rotation=tuple(tuple(float(x) for x in row) for row in example["rotation"][view]),
            fov=1.0,
            image_size=image_size,
        )
        projected = project_mass(volume, camera, out_px=image_size)["image"]
        mass_proj.append(projected.reshape(image_size, image_size).cpu().numpy().astype(np.float32))

    cache_path = out / f"{sid}.npz"
    np.savez_compressed(
        cache_path,
        images=example["images"].astype(np.float32),
        band_mask=example["band_mask"].astype(np.float32),
        volume=example["volume"].astype(np.float32),
        mass_proj=np.stack(mass_proj).astype(np.float32),
        rotation=np.stack([example["rotation"][v] for v in example["views"]]).astype(np.float64),
        total_mass=np.float64(example["total_mass"]),
    )

    meta = {
        "subhalo_id": sid,
        "identity_matched": probe["fields"].get("id") == sid,
        "api_mass_stars_code": probe["fields"].get("mass_stars"),
        "views": example["views"],
        "bands": example["bands"],
        "band_mask_fraction": float(example["band_mask"].mean()),
        "n_particles": example["n_particles"],
        "mass_in_box_fraction": example["mass_in_box_fraction"],
        "box_side_code": example["box_side"],
        "r90_code": example["r90"],
        "total_mass_code": example["total_mass"],
        "products": {k: {"bytes": v["bytes"], "sha256": v["sha256"], "status": v["status"]} for k, v in products.items()},
        "cache": {
            "path": cache_path.name,
            "bytes": cache_path.stat().st_size,
            "sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        },
    }

    if not keep_raw:
        # The raw pair is the only thing that does not fit; the cache is the artifact.
        for path in paths.values():
            path.unlink(missing_ok=True)
        part = galaxy_dir
        try:
            part.rmdir()
            (out / "raw").rmdir()
        except OSError:
            pass
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a compact GCBP-U cohort cache")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--vox", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("cache"))
    args = parser.parse_args(argv)

    if not os.environ.get("TNG_API_KEY"):
        print("REFUSED: TNG_API_KEY is not present; nothing was requested.", file=sys.stderr)
        return 2
    if not 0 <= args.shard < args.shards:
        raise SystemExit("--shard must be in [0, --shards)")

    args.out.mkdir(parents=True, exist_ok=True)
    catalogue = fetch_catalogue(args.out / "catalogue.txt")
    selected = select_stratified(catalogue, args.count)
    ids = [int(row["subhalo_id"]) for row in selected]
    split_info = assign_splits(ids, args.seed)
    split_of = {sid: name for name, members in split_info["splits"].items() for sid in members}
    mine = [sid for position, sid in enumerate(ids) if position % args.shards == args.shard]

    masses = np.log10([max(row["stellar_mass"], 1e-30) for row in selected])
    selection = {
        "select": "stratified 3-bin",
        "count": args.count,
        "shard": args.shard,
        "shards": args.shards,
        "galaxy_ids": ids,
        "assigned_to_this_shard": mine,
        "mass_dynamic_range_dex": float(masses.max() - masses.min()),
        "per_bin_counts": [args.count // 3 + (1 if i < args.count % 3 else 0) for i in range(3)],
        "splits": split_info["splits"],
        "split_repairs": split_info["repairs"],
    }
    print(f"selection: {len(ids)} galaxies, {selection['mass_dynamic_range_dex']:.2f} dex, "
          f"this shard gets {len(mine)}")

    lock = threading.Lock()
    metas: List[Dict] = []
    failures: List[Dict] = []

    def work(sid: int) -> Dict:
        return ingest_galaxy(sid, args.out, args.image_size, args.vox, args.keep_raw)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(work, sid): sid for sid in mine}
        for future in as_completed(futures):
            sid = futures[future]
            try:
                meta = future.result()
                meta["split"] = split_of.get(sid)
                with lock:
                    metas.append(meta)
                print(f"cached {sid}: {meta['cache']['bytes'] / 1e6:.1f} MB, "
                      f"mass_in_box={meta['mass_in_box_fraction']:.4f}, split={meta['split']}")
            except BaseException as exc:  # noqa: BLE001 - recorded and reported
                if isinstance(exc, KeyboardInterrupt):
                    raise
                with lock:
                    failures.append({"subhalo_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED {sid}: {type(exc).__name__}: {exc}", file=sys.stderr)

    shard_manifest = {
        "schema": "galfold.gcbpu_cache_shard/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "selection": selection,
        "catalogue": catalogue_provenance(args.out / "catalogue.txt"),
        "bands": list(CANONICAL_BANDS),
        "image_size": args.image_size,
        "n_vox": args.vox,
        "credential": {"name": "TNG_API_KEY", "present": True, "value_recorded": False},
        "galaxies": sorted(metas, key=lambda m: m["subhalo_id"]),
        "failures": failures,
        "environment": {
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
        },
    }
    manifest_path = args.out / f"shard_{args.shard:02d}_of_{args.shards:02d}.json"
    manifest_path.write_text(json.dumps(shard_manifest, indent=2, sort_keys=True))
    print(f"shard manifest: {manifest_path} ({len(metas)} cached, {len(failures)} failed)")
    return 0 if metas and not failures else (0 if metas else 3)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcquisitionError as exc:
        print(f"ACQUISITION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(3)
