#!/usr/bin/env python
"""Resolution audit for the Full-DR2 target: 64^3 versus 128^3 from the same particles.

The question this answers is *not* "does 128^3 look better". It is: what does the extra grid
actually represent, and how much of it is supported by the 100 x 100 input images?

Measured per galaxy, from the deposited cubes (never from an upsampled 64^3 cube):

* mass conservation and in/out-of-domain mass at both grids;
* half-mass and 90 %-mass radii, concentration ``r90 / r50``, and the mass inside 2 kpc and
  5 kpc;
* the mass difference between the direct 64^3 deposition and the 128^3 cube block-summed
  back to 64^3 -- i.e. how much the *same* physical model changes with the grid alone;
* occupancy: how many voxels hold mass, and how many of those hold less than a typical
  particle mass, which is the honest measure of how much of the 128^3 grid is
  single-particle noise rather than resolved structure;
* the pixel scales involved: native 0.1 kpc, stored 0.8 kpc (100 x 100 over 80 kpc),
  128^3 voxel 0.625 kpc.

A 128^3 grid is *finer than the stored images by construction*; that is a numerical
statement, not a claim of recovered 625 pc structure.

Usage::

    python scripts/audit/full_dr2_resolution.py --count 2 --out docs/evidence/full_dr2_128
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "data"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold import full_dr2 as FD  # noqa: E402
from galfold.cohort import download, product_url  # noqa: E402

import build_canonical_tensors as BCT  # noqa: E402

NATIVE_PIXEL_KPC = 0.1          # 800 px over 80 kpc
STORED_PIXEL_KPC = 0.1 * BCT.DOWN_FACTOR   # 100 px over 80 kpc = 0.8 kpc

__all__ = ["audit_cube", "compare_grids", "pixel_scale_report", "run_galaxy"]


def _radii(volume: np.ndarray, voxel_kpc: float) -> Dict[str, Any]:
    """Radii measured from the deposited cube (voxel centres), not from the particle list."""
    n = volume.shape[0]
    axis = (np.arange(n) + 0.5) * voxel_kpc - n * voxel_kpc / 2.0
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    radius = np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)
    mass = volume.astype(np.float64)
    order = np.argsort(radius, axis=None)
    cumulative = np.cumsum(mass.ravel()[order])
    total = float(mass.sum())
    if total <= 0:
        return {"r50_kpc": None, "r90_kpc": None, "concentration_r90_r50": None}
    flat_radius = radius.ravel()[order]
    r50 = float(flat_radius[np.searchsorted(cumulative, 0.5 * total)])
    r90 = float(flat_radius[np.searchsorted(cumulative, 0.9 * total)])
    return {
        "r50_kpc": r50,
        "r90_kpc": r90,
        "concentration_r90_r50": (r90 / r50) if r50 else None,
        "mass_within_2kpc": float(mass[radius <= 2.0].sum()),
        "mass_within_5kpc": float(mass[radius <= 5.0].sum()),
        "mass_within_2kpc_fraction": float(mass[radius <= 2.0].sum()) / total,
        "mass_within_5kpc_fraction": float(mass[radius <= 5.0].sum()) / total,
    }


def audit_cube(volume: np.ndarray, diagnostics: Dict[str, Any],
               contract: CC.TargetContract, typical_particle_msun: Optional[float] = None
               ) -> Dict[str, Any]:
    """Occupancy, structure and conservation for one deposited cube."""
    mass = volume.astype(np.float64)
    occupied = mass > 0
    n_occupied = int(occupied.sum())
    total = float(mass.sum())
    voxel_mass = mass[occupied] if n_occupied else np.array([0.0])
    below_particle = (float((voxel_mass < typical_particle_msun).mean() * 100.0)
                      if typical_particle_msun else None)
    return {
        "target_contract": contract.version,
        "n_vox": contract.n_vox,
        "voxel_kpc": contract.voxel_kpc,
        "in_domain_mass_msun": diagnostics.get("in_domain_mass_msun"),
        "out_of_domain_mass_msun": diagnostics.get("out_of_domain_mass_msun"),
        "out_of_domain_fraction": diagnostics.get("out_of_domain_fraction"),
        "deposited_mass_msun": float(total),
        "relative_conservation_residual": diagnostics.get("relative_conservation_residual"),
        "n_particles_in_domain": diagnostics.get("n_particles_in_domain"),
        "n_occupied_voxels": n_occupied,
        "occupied_fraction": n_occupied / float(volume.size),
        "median_occupied_voxel_mass_msun": float(np.median(voxel_mass)) if n_occupied else None,
        "max_occupied_voxel_mass_msun": float(voxel_mass.max()) if n_occupied else None,
        "percent_occupied_voxels_below_one_particle": below_particle,
        "particles_per_occupied_voxel": (
            float(diagnostics.get("n_particles_in_domain") or 0) / n_occupied
            if n_occupied else None),
        **_radii(volume, contract.voxel_kpc),
    }


def compare_grids(volume64: np.ndarray, volume128: np.ndarray) -> Dict[str, Any]:
    """How much does the *same physics* change when the grid doubles?"""
    downsampled = volume128.reshape(64, 2, 64, 2, 64, 2).sum(axis=(1, 3, 5))
    total = float(volume64.sum())
    if total <= 0:
        return {"comparable": False}
    difference = downsampled - volume64
    return {
        "comparable": True,
        "l1_relative_difference": float(np.abs(difference).sum() / total),
        "max_abs_voxel_difference_msun": float(np.abs(difference).max()),
        "central_8_voxel_l1_relative": float(
            np.abs(difference[28:36, 28:36, 28:36]).sum() / total),
        "note": ("the 128^3 cube is block-summed to 64^3 before comparison, so this isolates "
                 "grid resolution from total mass"),
        "flat_upsampling_used": False,
    }


def pixel_scale_report() -> Dict[str, Any]:
    """The pixel scales, stated so that grid resolution cannot be confused with resolution."""
    return {
        "native_image_kpc_per_pixel": NATIVE_PIXEL_KPC,
        "stored_image_kpc_per_pixel": STORED_PIXEL_KPC,
        "stored_image_side_px": BCT.IMAGE_SIZE,
        "target_voxel_kpc_64": CC.TARGET_CONTRACT.voxel_kpc,
        "target_voxel_kpc_128": CC.TARGET_128.voxel_kpc,
        "target_voxels_per_stored_pixel": (CC.TARGET_128.n_vox ** 3)
                                          / float(BCT.IMAGE_SIZE ** 2),
        "128_is_finer_than_images": CC.TARGET_128.voxel_kpc < STORED_PIXEL_KPC,
        "interpretation": (
            "the 128^3 grid is numerically finer than the stored 100x100 input by a factor "
            f"{STORED_PIXEL_KPC / CC.TARGET_128.voxel_kpc:.2f} in linear scale; it therefore "
            "represents the intrinsic mass distribution more finely than the images can "
            "constrain it, and no 625 pc structure is claimed to be independently "
            "recoverable from the images"),
    }


def run_galaxy(sid: int, work: Path, partition: str = "train") -> Dict[str, Any]:
    """Download one cutout once and deposit it on both grids."""
    import h5py

    started = time.time()
    cutout = work / f"cutout_{sid}.hdf5"
    record: Dict[str, Any] = {"subhalo_id": sid, "partition": partition, "ok": False}
    try:
        meta = BCT.api_metadata(sid)
        if not meta.get("ok"):
            raise FD.FullDR2Error(f"metadata unavailable: {meta.get('error')}")
        origin = np.asarray(meta["pos"], dtype=float)
        dl = download(product_url(sid, "cutout"), cutout, retries=3, timeout=3600)
        record["cutout"] = {k: dl.get(k) for k in ("status", "bytes", "sha256")}
        with h5py.File(cutout, "r") as handle:
            group = handle["PartType4"]
            header = handle["Header"] if "Header" in handle else handle
            header_attrs = dict(header.attrs)
            coords = np.asarray(group["Coordinates"], dtype=np.float64)
            masses = np.asarray(group["Masses"], dtype=np.float64)
            sft = np.asarray(group["GFM_StellarFormationTime"], dtype=np.float64)
            ids = np.asarray(group["ParticleIDs"], dtype=np.int64)
        genuine = sft > 0
        typical = float(np.median(masses[genuine])) if genuine.any() else None
        record["n_particles_total"] = int(coords.shape[0])
        record["n_particles_genuine"] = int(genuine.sum())
        cubes: Dict[str, np.ndarray] = {}
        audits: Dict[str, Any] = {}
        for label, contract in (("64", CC.TARGET_CONTRACT), ("128", CC.TARGET_128)):
            quantities = BCT.tensorise_particles(coords=coords, masses=masses, sft=sft, ids=ids,
                                                 header=header_attrs, origin=origin,
                                                 contract=contract)
            cubes[label] = quantities.pop("volume")
            typical_msun = (typical / 0.6774) if typical else None
            audits[label] = audit_cube(cubes[label], quantities["target_diagnostics"],
                                       contract, typical_particle_msun=typical_msun)
            audits[label]["genuine_mass_msun"] = quantities["populations"]["genuine_mass_msun"]
        record["grids"] = audits
        record["grid_comparison"] = compare_grids(cubes["64"], cubes["128"])
        record["ok"] = True
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        record["traceback"] = traceback.format_exc()[-800:]
    finally:
        record["duration_s"] = round(time.time() - started, 1)
        try:
            cutout.unlink(missing_ok=True)
        except OSError:
            pass
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="64^3 vs 128^3 resolution audit on real galaxies")
    ap.add_argument("--split", type=Path, default=Path("docs/evidence/full_tng50_dr2/split.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/full_dr2_128"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/full_dr2_resolution_work"))
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--partition", default="train")
    ap.add_argument("--minute-budget", type=float, default=45.0)
    args = ap.parse_args(argv)

    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    split = json.loads(args.split.read_text())
    if split.get("membership_sha256") != FD.full_dr2_contract(args.split).split_sha256:
        print("REFUSED: split membership hash does not match its own payload", file=sys.stderr)
        return 2
    candidates = [int(i) for i in split["partitions"][args.partition]
                  if int(i) not in set(CC.RESERVED_SUBHALO_IDS)]
    started = time.time()
    records: List[Dict[str, Any]] = []
    for sid in candidates:
        if len(records) >= args.count:
            break
        if (time.time() - started) / 60.0 > args.minute_budget:
            print("minute budget reached", flush=True)
            break
        print(f"[{args.partition}] {sid}: dual-grid audit", flush=True)
        record = run_galaxy(sid, args.work, args.partition)
        records.append(record)
        print(f"[{args.partition}] {sid}: {'ok' if record['ok'] else record.get('error')}",
              flush=True)

    ok = [r for r in records if r["ok"]]
    aggregate = {
        "n_requested": args.count,
        "n_audited": len(ok),
        "n_failed": len(records) - len(ok),
        "mean_l1_relative_difference": (
            float(np.mean([r["grid_comparison"]["l1_relative_difference"] for r in ok]))
            if ok else None),
        "max_l1_relative_difference": (
            float(np.max([r["grid_comparison"]["l1_relative_difference"] for r in ok]))
            if ok else None),
        "median_occupied_fraction_64": (
            float(np.median([r["grids"]["64"]["occupied_fraction"] for r in ok])) if ok else None),
        "median_occupied_fraction_128": (
            float(np.median([r["grids"]["128"]["occupied_fraction"] for r in ok])) if ok else None),
        "median_particles_per_occupied_voxel_64": (
            float(np.median([r["grids"]["64"]["particles_per_occupied_voxel"] for r in ok]))
            if ok else None),
        "median_particles_per_occupied_voxel_128": (
            float(np.median([r["grids"]["128"]["particles_per_occupied_voxel"] for r in ok]))
            if ok else None),
        "max_abs_conservation_residual_64": (
            float(max(abs(r["grids"]["64"]["relative_conservation_residual"] or 0.0)
                      for r in ok)) if ok else None),
        "max_abs_conservation_residual_128": (
            float(max(abs(r["grids"]["128"]["relative_conservation_residual"] or 0.0)
                      for r in ok)) if ok else None),
        "upsampling_used": False,
    }
    report = {
        "schema": "galfold.full_dr2.resolution_audit/v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_membership_sha256": split["membership_sha256"],
        "partition": args.partition,
        "pixel_scales": pixel_scale_report(),
        "aggregate": aggregate,
        "galaxies": records,
        "targets": {version: CC.SUPPORTED_TARGETS[version].as_dict()
                    for version in sorted(CC.SUPPORTED_TARGETS)},
        "baseline_64_immutable": True,
    }
    (args.out / "resolution_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(aggregate, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
