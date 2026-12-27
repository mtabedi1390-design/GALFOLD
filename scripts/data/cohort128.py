"""Cohort-128: deterministic selection, streaming acquisition and validation.

Design constraints established by measurement, not assumption:

* One galaxy costs ~954 MB of raw products (596 MB atlas + ~358 MB cutout), so
  128 galaxies is ~122 GB - far beyond a runner's ~14 GB of disk. Raw bytes are
  therefore streamed one galaxy at a time, reduced to a small validation record
  and deleted. Peak disk is one galaxy, not the cohort.
* The particle-level contract (genuine stars vs wind-phase, unit conversions,
  periodic wrapping, CIC projection, mass retention) already exists and is
  reused from ``scripts/audit/r2_stage3_orchestrator.py`` rather than
  reimplemented, so Cohort-128 and the ten-galaxy camera audit cannot drift.
* Acquisition is resumable: a galaxy already recorded as validated in the
  manifest is not downloaded again.

Credentials: ``TNG_API_KEY`` only, via ``galfold.cohort``. Never logged.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "audit"))
sys.path.insert(0, str(_REPO / "scripts" / "data"))

from galfold.cohort import (  # noqa: E402
    AcquisitionError,
    catalogue_provenance,
    download,
    fetch_catalogue,
    product_url,
    storage_projection,
)

# The ten reserved camera-audit galaxies (frozen split, camera contract v6).
RESERVED = {208816: "calibration", 601997: "calibration", 544697: "calibration",
            208818: "calibration", 582137: "calibration", 184935: "calibration",
            63891: "validation", 63871: "validation", 418335: "validation",
            610988: "validation"}

BANDS = ("u", "g", "r", "i", "z")
VIEWS = ("O1", "O2", "O3", "O4", "O5")
SELECTION_SEED = 2026

# Mirrors of the frozen projection contract in scripts/audit/r2_stage3_orchestrator.py.
# They are duplicated only so the pixel area applied to published surface densities
# is explicit here; test_cohort128.py pins them to the orchestrator's values so they
# cannot drift.
N_PIX = 800
PIXEL_KPC = 0.1
SELECTION_POLICY = (
    "deterministic stratified sample of the published DR2 catalogue by log-stellar-mass "
    "tercile: evenly spaced quantile positions including both tercile endpoints, with "
    "the reserved camera-audit galaxies excluded; the algorithm uses catalogue "
    "metadata only and takes no seed, so the selection cannot drift between runs"
)


# --------------------------------------------------------------------- selection
def select_cohort(catalogue: Sequence[Dict[str, float]], count: int = 128,
                  reserved: Sequence[int] = tuple(RESERVED)) -> List[Dict[str, object]]:
    """Deterministic, reproducible selection of ``count`` galaxies.

    Policy (fixed, documented, not tuned to any outcome): drop entries with
    non-positive stellar mass or reserved IDs, split the rest into log-mass
    terciles, and take evenly spaced interior quantiles from each tercile. Every
    returned row carries the rationale used to select it.
    """
    reserved = set(int(r) for r in reserved)
    usable = [row for row in catalogue
              if row.get("stellar_mass", 0) > 0 and int(row["subhalo_id"]) not in reserved]
    if not usable:
        raise AcquisitionError("catalogue has no usable rows after exclusions")
    usable.sort(key=lambda row: (row["stellar_mass"], row["subhalo_id"]))
    n = len(usable)
    tercile_bounds = [0, n // 3, 2 * n // 3, n]
    selected: List[Dict[str, object]] = []
    base, remainder = divmod(count, 3)
    for t in range(3):
        lo, hi = tercile_bounds[t], tercile_bounds[t + 1]
        block = usable[lo:hi]
        want = base + (1 if t < remainder else 0)
        if want <= 0 or not block:
            continue
        for position in _interior_positions(len(block), want):
            row = block[position]
            selected.append({
                "subhalo_id": int(row["subhalo_id"]),
                "snapshot": 99,
                "stellar_mass_catalogue": row.get("stellar_mass"),
                "gas_mass_catalogue": row.get("gas_mass"),
                "dm_mass_catalogue": row.get("dm_mass"),
                "sfr_catalogue": row.get("sfr"),
                "mass_tercile": t + 1,
                "tercile_size": len(block),
                "rank_in_tercile": position,
                "rank_in_tercile_fraction": round(position / max(len(block) - 1, 1), 6),
                "selection_rationale": (f"log-mass tercile {t + 1}/3, interior quantile "
                                        f"{position}/{max(len(block) - 1, 1)}"),
                "reserved_camera_audit": False,
            })
    # deterministic fill if rounding left us short
    chosen = {row["subhalo_id"] for row in selected}
    for row in usable:
        if len(selected) >= count:
            break
        if int(row["subhalo_id"]) in chosen:
            continue
        selected.append({"subhalo_id": int(row["subhalo_id"]), "snapshot": 99,
                         "stellar_mass_catalogue": row.get("stellar_mass"),
                         "mass_tercile": None, "tercile_size": None, "rank_in_tercile": None,
                         "rank_in_tercile_fraction": None,
                         "selection_rationale": "deterministic fill (interior quantiles exhausted)",
                         "reserved_camera_audit": False})
        chosen.add(int(row["subhalo_id"]))
    return selected[:count]


def _interior_positions(n: int, want: int) -> List[int]:
    """Evenly spaced positions across ``[0, n-1]``, deduplicated.

    Note that the spacing ``round(i * (n - 1) / (want - 1))`` **anchors at both
    endpoints**, so for ``want > 1`` the lightest and heaviest galaxy of the
    tercile are always selected. The recorded policy text for the first cohort
    called these "interior quantiles", which was inaccurate; the behaviour is
    intentional (wider coverage) and is left unchanged so the committed cohort
    stays valid. No seed enters this function.
    """
    if want <= 0 or n <= 0:
        return []
    if want == 1:
        return [n // 2]
    span = n - 1
    picks = [int(round(i * span / (want - 1))) for i in range(want)]
    out: List[int] = []
    for p in picks:
        p = min(max(p, 0), n - 1)
        if p not in out:
            out.append(p)
    i = 0
    while len(out) < want and i < n:   # deterministic fill for rounding collisions
        if i not in out:
            out.append(i)
        i += 1
    return sorted(out[:want])


def selection_record(count: int, reserved: Sequence[int]) -> Dict[str, object]:
    ids = sorted(int(r) for r in reserved)
    digest = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()
    return {"policy": SELECTION_POLICY, "seed": SELECTION_SEED, "requested_count": count,
            "catalogue_column_units": "code units as published by the DR2 catalogue",
            "reserved_camera_audit_ids": ids, "reserved_count": len(ids),
            "reserved_sha256": digest,
            "reserved_rule": "the ten camera-audit galaxies are never selected into the cohort"}


# ----------------------------------------------------------------- DR2 inventory
def classify_member(name: str) -> Optional[Dict[str, object]]:
    """Classify one atlas member by filename (no guessing beyond the contract)."""
    base = Path(name).name
    if not base.lower().endswith(".fits"):
        return None
    stem = base[:-5]
    parts = stem.split("_")
    kind = {"view": None, "band": None, "nodust": False, "product": "unknown"}
    m = stem.upper()
    if "STELLARMASS" in m.replace("STELLAR_MASS", "STELLARMASS"):
        kind["product"] = "stellar_mass_map"
    for view in VIEWS:
        if f"_{view}_" in f"_{m}_" or m.endswith(f"_{view}") or f"_{view}_" in m:
            kind["view"] = view
            break
    for band in BANDS:
        if f"_{band.upper()}_" in f"_{m}_" or m.endswith(f"_{band.upper()}") or f"_{band.upper()}_" in m:
            kind["band"] = band
            break
    if "NODUST" in m:
        kind["nodust"] = True
    # a stellar-mass map keeps its identity even when its name also carries a
    # band; the band token is metadata, not a statement that the file is an image
    if kind["product"] != "stellar_mass_map" and kind["view"] and kind["band"]:
        kind["product"] = "broadband_intensity"
    return kind


def dr2_inventory(archive: Path, max_members: int = 4000) -> Dict[str, object]:
    """Full member inventory: checksums, dimensions, units, finite fractions.

    Every member is hashed, so an archive cannot silently change. FITS members
    are opened and measured; non-FITS members are hashed and recorded as-is.
    Absence of a band or view is recorded as absence - never as zeros.
    """
    import numpy as np
    from astropy.io import fits

    archive_sha = _sha256(archive)
    members: List[Dict[str, object]] = []
    grid: Dict[str, Dict[str, List[bool]]] = {}
    malformed: List[Dict[str, object]] = []
    units: set = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            if len(members) >= max_members:
                break
            fh = tar.extractfile(member)
            if fh is None:
                continue
            blob = fh.read()
            entry: Dict[str, object] = {"member": member.name, "bytes": len(blob),
                                       "sha256": hashlib.sha256(blob).hexdigest()}
            cls = classify_member(member.name)
            if cls:
                entry.update({k: cls[k] for k in ("view", "band", "nodust", "product")})
            if member.name.lower().endswith((".fits", ".fit", ".fits.gz")):
                try:
                    with fits.open(io.BytesIO(blob), memmap=False) as hdul:
                        data = None
                        for hdu in hdul:
                            if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) == 2:
                                data = np.asarray(hdu.data, dtype=float)
                                hdr = hdu.header
                                break
                        if data is None:
                            malformed.append({"member": member.name, "reason": "no 2D image HDU"})
                            members.append(entry)
                            continue
                        finite = np.isfinite(data)
                        entry.update({
                            "shape": list(data.shape),
                            "bunit": (hdr.get("BUNIT") or "").strip(),
                            "pixel_scale_deg": hdr.get("CDELT1") or hdr.get("CD1_1"),
                            "has_ctype": bool(hdr.get("CTYPE1")),
                            "finite_fraction": round(float(finite.mean()), 6),
                            "min": float(np.nanmin(data)) if finite.any() else None,
                            "max": float(np.nanmax(data)) if finite.any() else None,
                            "sum": float(np.nansum(data)),
                        })
                        if entry["bunit"]:
                            units.add(str(entry["bunit"]))
                except Exception as exc:  # noqa: BLE001
                    malformed.append({"member": member.name, "reason": f"{type(exc).__name__}: {exc}"})
            members.append(entry)
            if cls and cls["view"] and cls["band"] and cls["product"] == "broadband_intensity":
                cell = grid.setdefault(cls["view"], {}).setdefault(cls["band"], [False, False])
                cell[1 if cls["nodust"] else 0] = True

    completeness = {v: {b: {"attenuated": grid.get(v, {}).get(b, [False, False])[0],
                            "nodust": grid.get(v, {}).get(b, [False, False])[1]}
                        for b in BANDS} for v in VIEWS}
    # the real archives carry each product twice (TNG<id>_ and TNG0<id>_); record
    # duplicates explicitly instead of silently collapsing them
    seen: Dict[tuple, int] = {}
    for m in members:
        if not m.get("product") or m["product"] == "unknown":
            continue
        key = (m["product"], m.get("view"), m.get("band"), bool(m.get("nodust")))
        seen[key] = seen.get(key, 0) + 1
    duplicates = [{"product": k[0], "view": k[1], "band": k[2], "nodust": k[3], "count": v}
                  for k, v in sorted(seen.items(), key=lambda kv: str(kv[0])) if v > 1]
    smass = [m for m in members if m.get("product") == "stellar_mass_map"]
    classes: Dict[str, int] = {}
    for m in members:
        label = "|".join((str(m.get("product") or "unclassified"), str(m.get("view") or "-"),
                          str(m.get("band") or "-"),
                          "nodust" if m.get("nodust") else "attenuated"))
        classes[label] = classes.get(label, 0) + 1
    sample = sorted({m["member"] for m in smass})[:6]
    sample += sorted({m["member"] for m in members if m.get("product") != "stellar_mass_map"})[:6]
    dims = {tuple(m["shape"]) for m in members if m.get("shape")}
    return {"archive_sha256": archive_sha, "archive_bytes": archive.stat().st_size,
            "n_members": len(members), "members": members,
            "malformed": malformed, "units_present": sorted(units),
            "band_view_completeness": completeness, "image_shapes": sorted(map(list, dims)),
            "stellar_mass_maps": [{"member": m["member"], "shape": m.get("shape"),
                                   "bunit": m.get("bunit"), "sum": m.get("sum"),
                                   "finite_fraction": m.get("finite_fraction")} for m in smass],
            "n_stellar_mass_maps": len(smass),
            "duplicate_products": duplicates[:40],
            "n_duplicate_products": len(duplicates),
            "n_fits_members": sum(1 for m in members if "shape" in m or "bunit" in m),
            "member_classes": classes,
            "sample_member_names": sample}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- per galaxy
def acquire_and_validate(sid: int, work: Path, budget_bytes: int) -> Dict[str, object]:
    """Download, validate and reduce one galaxy; raw bytes are deleted afterwards.

    Reuses ``r2_stage3_orchestrator.process`` for the particle contract so the
    cohort inherits the audit's semantics exactly (genuine stars = SFT > 0,
    wind = SFT <= 0, unit conversion, periodic wrapping, CIC, retention).
    """
    import numpy as np
    import r2_stage3_orchestrator as O

    t0 = time.time()
    rec: Dict[str, object] = {"subhalo_id": sid, "snapshot": 99, "stage": "start",
                              "validated": False}
    work.mkdir(parents=True, exist_ok=True)
    try:
        part, particle_attempts = None, []
        for attempt in range(PARTICLE_ATTEMPTS):
            part = O.process(sid, "cohort", work)
            particle_attempts.append({"attempt": attempt + 1, "stage": part.get("stage"),
                                      "error": part.get("error")})
            if not part.get("error") or not _retryable(part.get("error")):
                break
            if attempt + 1 < PARTICLE_ATTEMPTS:
                delay = min(90.0, 5.0 * (2 ** attempt)) * (0.5 + random.random() / 2.0)
                print(f"{sid}: retrying after '{part.get('error')}' in {delay:.0f}s", flush=True)
                time.sleep(delay)
        rec["particle_attempts"] = particle_attempts
        rec["particle"] = {k: part.get(k) for k in
                           ("stage", "catalogue_status", "populations", "catalogue",
                            "reconciliation", "formation_time_stats", "checks", "views",
                            "antipodal", "inside_fraction", "units",
                            "error", "exception_class", "duration_s")}
        if part.get("error"):
            rec["stage"] = "particle_failed"
            rec["error"] = part["error"]
            rec["raw_peak_bytes"] = 0
            return rec
        rec["stage"] = "particle_ok"

        atlas = work / f"atlas_{sid}.tar.gz"
        dl = download(product_url(sid, "atlas"), atlas, retries=3, timeout=3600)
        rec["atlas_download"] = {k: dl.get(k) for k in ("status", "bytes", "sha256", "attempts")}
        if not atlas.exists() or atlas.stat().st_size == 0:
            rec["stage"] = "atlas_failed"
            rec["error"] = f"atlas download status {dl.get('status')}"
            return rec
        peak = atlas.stat().st_size
        rec["raw_peak_bytes"] = int(peak)
        if peak > budget_bytes:
            rec["stage"] = "budget_exceeded"
            rec["error"] = f"raw peak {peak} exceeds remaining budget {budget_bytes}"
            return rec

        inv = dr2_inventory(atlas)
        rec["dr2"] = {k: inv[k] for k in ("archive_sha256", "archive_bytes", "n_members",
                                          "malformed", "units_present", "band_view_completeness",
                                          "image_shapes", "n_stellar_mass_maps",
                                          "n_duplicate_products")}
        rec["dr2"]["member_classes"] = inv.get("member_classes")
        rec["dr2"]["sample_member_names"] = inv.get("sample_member_names")
        rec["dr2"]["members_sha256_manifest"] = hashlib.sha256(
            json.dumps([[m["member"], m["sha256"]] for m in inv["members"]],
                       sort_keys=True).encode()).hexdigest()

        # cross-pipeline consistency: our CIC projection (x-mirror frozen transform)
        # against the DR2 stellar-mass map, per view
        cross = {}
        try:
            smaps = _read_stellar_mass_maps(atlas) if inv["stellar_mass_maps"] else {}
        except Exception as exc:  # noqa: BLE001
            smaps = {}
            rec["cross_pipeline_error"] = f"stellar-mass maps unreadable: {type(exc).__name__}: {exc}"
        rec["dr2"]["stellar_mass_views"] = sorted(k for k in smaps if k)
        rec["dr2"]["stellar_mass_members_outside_frozen_views"] = [
            m["member"] for m in inv["stellar_mass_maps"]
            if (classify_member(m["member"]) or {}).get("view") not in VIEWS]
        maps80 = part.get("mass_maps80") or {}
        for view in VIEWS:
          try:
            got = smaps.get(view)
            ours = maps80.get(view)
            if got is None or ours is None:
                cross[view] = {"status": "absent",
                               "ours": ours is not None, "published": got is not None}
                continue
            pub = _downsample_to(got["data"], ours.shape[0])
            entry = {
                "status": "compared",
                "corr_xmirror": _corr(ours[:, ::-1], pub),
                "corr_direct": _corr(ours, pub),
                "our_sum_msun": float(np.nansum(ours)),
                "published_sum": float(np.nansum(got["data"])),
                "published_bunit": got["bunit"],
                "published_shape": list(got["data"].shape),
                "unit_note": "published surface densities are converted to a mass with the "
                             "declared pixel area before any ratio is taken"}
            area = _pixel_area_for(got["bunit"], PIXEL_KPC)
            if area is None:
                entry["mass_comparison"] = "unhandled published unit"
            else:
                entry["pixel_area_applied"] = area
                published_mass = entry["published_sum"] * area["value"]
                entry["published_mass_msun"] = published_mass
                if entry["our_sum_msun"] and published_mass:
                    entry["mass_ratio"] = entry["our_sum_msun"] / published_mass
                    entry["pixel_area_assumption"] = (
                        "DR2 carries no usable WCS, so the frozen contract's %.1f kpc/pixel "
                        "over the %.0f kpc field is assumed for the published map too"
                        % (PIXEL_KPC, 800 * PIXEL_KPC))
            cross[view] = entry
          except Exception as exc:  # noqa: BLE001
            cross[view] = {"status": "comparison_failed",
                           "error": f"{type(exc).__name__}: {exc}"}
        rec["cross_pipeline"] = cross
        rec["stage"] = "validated"
        rec["validated"] = True
        rec["duration_s"] = round(time.time() - t0, 1)
        return rec
    except Exception as exc:  # noqa: BLE001
        rec["stage"] = "exception"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-1500:]
        rec["duration_s"] = round(time.time() - t0, 1)
        return rec
    finally:
        for pattern in (f"atlas_{sid}.tar.gz", f"c_{sid}.hdf5", f"a_{sid}.tar.gz"):
            try:
                (work / pattern).unlink(missing_ok=True)
            except OSError:
                pass


def _read_stellar_mass_maps(archive: Path) -> Dict[str, "object"]:
    """Load DR2 ``stellarmass`` maps per view. Units are preserved, not converted.

    Preference per view: a map whose name carries no band wins over a banded one,
    so the choice does not depend on archive ordering.
    """
    import numpy as np
    from astropy.io import fits

    cand: Dict[str, Dict[Optional[str], object]] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            cls = classify_member(member.name)
            if not cls or cls.get("product") != "stellar_mass_map":
                continue
            view = cls.get("view")
            # a member whose view cannot be parsed is recorded by the inventory's
            # member classes; it must not enter a keyed map or a sorted() call
            if not view:
                continue
            if cls.get("band") in cand.get(view, {}):
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            try:
                with fits.open(io.BytesIO(fh.read()), memmap=False) as hdul:
                    for hdu in hdul:
                        if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) == 2:
                            cand.setdefault(view, {})[cls.get("band")] = {
                                "data": np.asarray(hdu.data, dtype=float),
                                "bunit": (hdu.header.get("BUNIT") or "").strip()}
                            break
            except Exception:  # noqa: BLE001
                continue
    out: Dict[str, object] = {}
    for view, by_band in cand.items():
        picked = by_band.get(None) if None in by_band else by_band[sorted(by_band)[0]]
        out[view] = {"data": picked["data"], "bunit": picked["bunit"],
                     "sum": float(np.nansum(picked["data"]))}
    return out


PARTICLE_ATTEMPTS = 3


def _retryable(error: object) -> bool:
    """Transport failures are worth retrying; a 404 means the product is absent."""
    text = str(error or "").lower()
    if "http 404" in text:
        return False
    return any(tok in text for tok in ("http 403", "http 429", "http 500", "http 502",
                                       "http 503", "http 504", "timed out", "timeout",
                                       "urlopen error", "connection reset", "connection aborted"))


def _pixel_area_for(bunit: str, pixel_kpc: float) -> Optional[Dict[str, object]]:
    """Pixel area expressed in the length family of a surface-density unit.

    Returns None for units this cohort does not convert, rather than guessing.
    """
    u = (bunit or "").lower().replace("**", "").replace("^", "").replace(" ", "")
    area_pc2 = (pixel_kpc * 1000.0) ** 2
    if u.endswith("/pc2") or u.endswith("pc-2"):
        return {"value": area_pc2, "unit": "pc^2", "source": f"{pixel_kpc} kpc/pixel"}
    if u.endswith("/kpc2") or u.endswith("kpc-2"):
        return {"value": pixel_kpc ** 2, "unit": "kpc^2", "source": f"{pixel_kpc} kpc/pixel"}
    return None


def _downsample_to(img, size: int):
    """Block-average an image down to ``size`` x ``size``.

    The argument is the *target* size, not the block size. Conflating the two
    silently produced a 10x10 array from an 800x800 map on the first real run,
    which then failed to broadcast against the 80x80 projection. The output shape
    is therefore asserted rather than assumed.
    """
    import numpy as np

    img = np.asarray(img, float)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D map, got shape {img.shape}")
    if size <= 0 or size > img.shape[0] or size > img.shape[1]:
        raise ValueError(f"cannot downsample {img.shape} to {size}")
    if img.shape[0] % size or img.shape[1] % size:
        raise ValueError(f"{img.shape} is not an integer multiple of {size}")
    block = img.shape[0] // size
    out = img.reshape(size, block, size, block).mean(axis=(1, 3))
    if out.shape != (size, size):
        raise ValueError(f"downsample contract violated: {img.shape} -> {out.shape}")
    return out


def _corr(a, b) -> Optional[float]:
    import numpy as np
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 100 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


# ------------------------------------------------------------------------ driver
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Cohort-128 selection, acquisition and validation")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--max-galaxies", type=int, default=None,
                        help="stop after N galaxies this run (resumable across runs)")
    parser.add_argument("--max-gb", type=float, default=10.0, help="raw-download budget")
    parser.add_argument("--out", type=Path, default=Path("docs/evidence/cohort128"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/cohort128_work"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/cohort128_cache"))
    parser.add_argument("--refetch", default="",
                        help="comma-separated subhalo ids to re-acquire even if already validated")
    parser.add_argument("--emit-split", action="store_true",
                        help="write split.json from existing evidence and exit (no network)")
    parser.add_argument("--minute-budget", type=float, default=240.0,
                        help="stop starting new galaxies after this many minutes")
    args = parser.parse_args(argv)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "galaxies").mkdir(exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    summary_path = out / "cohort_summary.json"
    started = time.time()

    if args.emit_split:
        return _write_split(out, manifest_path, args.count)

    catalogue = fetch_catalogue(args.cache / "baes24_tng50_skirt_atlas.txt")
    prov = catalogue_provenance(args.cache / "baes24_tng50_skirt_atlas.txt")
    selected = select_cohort(catalogue, args.count)
    (out / "selection.json").write_text(json.dumps(
        {**selection_record(args.count, RESERVED), "catalogue": prov,
         "catalogue_rows": len(catalogue), "selected": selected,
         "selected_count": len(selected),
         "selected_ids_sha256": hashlib.sha256(
             ",".join(str(r["subhalo_id"]) for r in selected).encode()).hexdigest()}, indent=2) + "\n")
    print(f"catalogue={len(catalogue)} selected={len(selected)} reserved_excluded={len(RESERVED)}", flush=True)

    done = _validated_ids(manifest_path)
    refetch = {int(x) for x in str(args.refetch).replace(" ", "").split(",") if x}
    if refetch:
        # re-acquisition is requested explicitly, so resume does not skip them
        done -= refetch
    budget_bytes = int(args.max_gb * 1e9)
    used = 0
    attempted = 0
    for row in selected:
        sid = int(row["subhalo_id"])
        if sid in done:
            continue
        if args.max_galaxies is not None and attempted >= args.max_galaxies:
            break
        if used >= budget_bytes:
            print("budget exhausted; stopping", flush=True)
            break
        if (time.time() - started) / 60.0 > args.minute_budget:
            print("time budget exhausted; stopping", flush=True)
            break
        attempted += 1
        rec = acquire_and_validate(sid, args.work, budget_bytes - used)
        rec["selection"] = {k: row.get(k) for k in ("mass_tercile", "selection_rationale",
                                                    "stellar_mass_catalogue")}
        used += int(rec.get("raw_peak_bytes") or 0)
        _atomic_json(out / "galaxies" / f"{sid}.json", rec)
        _append(manifest_path, {"subhalo_id": sid, "snapshot": 99, "stage": rec.get("stage"),
                                "error": rec.get("error"),
                                "validated": rec.get("stage") == "validated",
                                "archive_sha256": (rec.get("dr2") or {}).get("archive_sha256"),
                                "n_members": (rec.get("dr2") or {}).get("n_members"),
                                "raw_peak_bytes": rec.get("raw_peak_bytes"),
                                "duration_s": rec.get("duration_s")})
        print(f"{sid}: {rec.get('stage')} ({rec.get('duration_s')}s) used={used/1e9:.2f}GB", flush=True)

    summary = _summarise(out, manifest_path, selected, prov, args, time.time() - started)
    _atomic_json(summary_path, summary)
    if _validated_ids(manifest_path):
        _write_split(out, manifest_path, args.count)
    print(json.dumps({k: summary[k] for k in ("counts", "budget", "completeness")}, indent=2)[:2000])
    return 0


def _validated_ids(manifest: Path) -> set:
    if not manifest.exists():
        return set()
    done = set()
    for line in manifest.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("validated"):
            done.add(int(rec["subhalo_id"]))
    return done


def _append(path: Path, record: Dict[str, object]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _atomic_json(path: Path, payload: Dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


SPLIT_SEED = 2027
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def make_split(rows: Sequence[Dict[str, object]], seed: int = SPLIT_SEED) -> Dict[str, object]:
    """Galaxy-level partition, stratified by mass tercile.

    A partition is a property of the galaxy, so every view, band and product of a
    galaxy lands in the same partition by construction: membership is a list of
    subhalo ids, never of files. Within each tercile the ids are ordered by a
    seeded hash and cut at the declared fractions, which makes the split
    reproducible from (seed, membership) alone and keeps the partitions balanced
    in stellar mass. No training is performed on it here.
    """
    strata: Dict[str, List[int]] = {}
    for row in rows:
        sid = int(row["subhalo_id"])
        if sid in RESERVED:
            raise ValueError(f"reserved camera-audit galaxy {sid} cannot join the cohort split")
        key = str(row.get("mass_tercile") if row.get("mass_tercile") is not None else "unknown")
        strata.setdefault(key, []).append(sid)

    parts: Dict[str, List[int]] = {name: [] for name in SPLIT_FRACTIONS}
    for key in sorted(strata):
        ids = sorted(strata[key], key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        n = len(ids)
        cut_train = int(round(n * SPLIT_FRACTIONS["train"]))
        cut_val = int(round(n * (SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["val"])))
        parts["train"] += ids[:cut_train]
        parts["val"] += ids[cut_train:cut_val]
        parts["test"] += ids[cut_val:]

    for name in parts:
        parts[name] = sorted(parts[name])
    all_ids = sorted(i for ids in parts.values() for i in ids)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("split partitions overlap")
    membership = json.dumps({k: parts[k] for k in sorted(parts)}, sort_keys=True)
    tercile_of = {int(r["subhalo_id"]): r.get("mass_tercile") for r in rows}
    return {
        "schema": "galfold.cohort128.split/v1",
        "seed": seed,
        "policy": ("galaxy-level, stratified by stellar-mass tercile; ids ordered by "
                   "sha256(seed:id) inside each tercile and cut at 0.70/0.15/0.15"),
        "fractions": SPLIT_FRACTIONS,
        "assignment_unit": "subhalo id (a galaxy carries all of its views, bands and products)",
        "reserved_camera_audit_ids_excluded": sorted(RESERVED),
        "partitions": {k: {"n": len(v), "subhalo_ids": v,
                           "tercile_composition": _tercile_counts(
                               [{"selection": {"mass_tercile": tercile_of.get(i)}} for i in v])}
                       for k, v in parts.items()},
        "n_total": len(all_ids),
        "membership_sha256": hashlib.sha256(membership.encode()).hexdigest(),
        "training_performed": False,
        "note": ("a reproducible partition for future work; nothing in this mission trained "
                 "on it, and the ten camera-audit galaxies are not members of any partition"),
    }


def _write_split(out: Path, manifest: Path, count: int) -> int:
    """Emit the split from evidence already on disk (no network access needed)."""
    rows = []
    for sid in sorted(_validated_ids(manifest)):
        path = out / "galaxies" / f"{sid}.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        rows.append({"subhalo_id": sid,
                     "mass_tercile": (rec.get("selection") or {}).get("mass_tercile")})
    split = make_split(rows, SPLIT_SEED)
    split["requested_count"] = count
    split["validated_in_evidence"] = len(rows)
    _atomic_json(out / "split.json", split)
    print(json.dumps({k: split["partitions"][k]["n"] for k in split["partitions"]}), flush=True)
    print(f"membership_sha256={split['membership_sha256']}", flush=True)
    return 0


def _median(xs) -> Optional[float]:
    import statistics as st
    vals = [float(x) for x in xs if x is not None]
    return round(st.median(vals), 1) if vals else None


def _stellar_residual_ppm(records: List[Dict[str, object]]) -> List[Optional[float]]:
    """(our stellar mass - catalogue stellar mass) / catalogue, in ppm.

    Uses the unrounded masses in each record; the orchestrator's own residual field
    is rounded to five decimals and is not precise enough for a ppm statement.
    """
    out: List[Optional[float]] = []
    for rec in records:
        part = rec.get("particle") or {}
        ours = ((part.get("populations") or {}).get("B_stars") or {}).get("mass_msun")
        cat = (part.get("catalogue") or {}).get("mass_stars_msun")
        if ours is None or not cat:
            out.append(None)
            continue
        out.append(abs(float(ours) - float(cat)) / float(cat) * 1e6)
    return out


def _qa_aggregates(records: List[Dict[str, object]]) -> Dict[str, object]:
    """Cohort-level distributions behind the headline count.

    Every number is a median or an extremum over galaxies that were actually
    validated; nothing is synthesised for the ones that failed, and the failure
    taxonomy is reported alongside.
    """
    import statistics as st

    def med(xs):
        xs = [float(x) for x in xs if x is not None]
        return round(st.median(xs), 6) if xs else None

    def mx(xs):
        xs = [abs(float(x)) for x in xs if x is not None]
        return round(max(xs), 6) if xs else None

    def validated(rec: Dict[str, object]) -> bool:
        flag = rec.get("validated")
        return bool(flag) if flag is not None else rec.get("stage") == "validated"

    ok = [r for r in records if validated(r)]
    stages: Dict[str, int] = {}
    for r in records:
        key = str(r.get("stage"))
        stages[key] = stages.get(key, 0) + 1

    retention, residual = {}, {}
    for view in VIEWS:
        retention[view] = {"median": med([((r.get("particle") or {}).get("views") or {})
                                          .get(view, {}).get("mass_fraction_inside") for r in ok])}
        residual[view] = {"max_abs": mx([((r.get("particle") or {}).get("views") or {})
                                         .get(view, {}).get("conservation_residual") for r in ok])}

    cross = {}
    for view in VIEWS:
        entries = [(r.get("cross_pipeline") or {}).get(view) or {} for r in ok]
        compared = [e for e in entries if e.get("status") == "compared"]
        cross[view] = {
            "n_compared": len(compared),
            "median_corr_xmirror": med([e.get("corr_xmirror") for e in compared]),
            "median_corr_direct": med([e.get("corr_direct") for e in compared]),
            "median_mass_ratio": med([e.get("mass_ratio") for e in compared]),
            "n_wins_xmirror": sum(1 for e in compared
                                  if (e.get("corr_xmirror") or 0) > (e.get("corr_direct") or 0)),
            "n_unhandled_unit": sum(1 for e in entries
                                    if e.get("mass_comparison") == "unhandled published unit"),
        }

    pops = [(r.get("particle") or {}).get("populations") or {} for r in ok]
    recon = [(r.get("particle") or {}).get("reconciliation") or {} for r in ok]
    dr2 = [r.get("dr2") or {} for r in ok]
    return {
        "schema": "galfold.cohort128.qa/v1",
        "stage_taxonomy": stages,
        "retention_mass_fraction_inside": retention,
        "conservation_residual_abs_max": residual,
        "cross_pipeline_vs_published_stellarmass": cross,
        "populations": {
            "genuine_stars_total": int(sum(int((x.get("B_stars") or {}).get("n") or 0) for x in pops)),
            "genuine_stars_mass_msun_median": med([(x.get("B_stars") or {}).get("mass_msun") for x in pops]),
            "wind_total": int(sum(int((x.get("C_wind") or {}).get("n") or 0) for x in pops)),
            "wind_mass_msun_median": med([(x.get("C_wind") or {}).get("mass_msun") for x in pops]),
            "n_galaxies_with_wind_particles": sum(1 for x in pops
                                                  if int((x.get("C_wind") or {}).get("n") or 0) > 0),
            "wind_mass_fraction_median": med([x.get("wind_mass_fraction") for x in pops]),
            "decomposition_residual_max_msun": mx([x.get("decomposition_residual_msun") for x in pops]),
        },
        # the orchestrator stores this residual rounded to five decimals, which
        # collapses ~1e-7 values to -0.0; recompute it from the full-precision
        # masses it also stores rather than reporting a rounding artefact
        "catalogue_reconciliation": {
            "median_abs_stellar_relative_residual_ppm": med(
                [x for x in _stellar_residual_ppm(ok)]),
            "max_abs_stellar_relative_residual_ppm": mx(
                [x for x in _stellar_residual_ppm(ok)]),
            "exact_masses_available": sum(1 for x in _stellar_residual_ppm(ok) if x is not None),
            "n_wind_explains_discrepancy": sum(1 for x in recon
                                               if x.get("wind_explains_discrepancy")),
        },
        "dr2": {
            "median_archive_bytes": med([x.get("archive_bytes") for x in dr2]),
            "n_members_values": sorted({int(x.get("n_members") or 0) for x in dr2}),
            "galaxies_with_malformed_members": sum(1 for x in dr2 if x.get("malformed")),
            "galaxies_without_stellar_mass_maps": sum(1 for x in dr2
                                                      if not x.get("n_stellar_mass_maps")),
            "units_present_union": sorted({u for x in dr2 for u in (x.get("units_present") or [])}),
            "image_shapes_union": sorted({tuple(s) for x in dr2
                                          for s in (x.get("image_shapes") or [])}),
        },
        "selection_of_validated": {
            "tercile_counts": _tercile_counts(ok),
        },
    }


def _tercile_counts(records: List[Dict[str, object]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in records:
        t = str(((r.get("selection") or {}).get("mass_tercile")))
        out[t] = out.get(t, 0) + 1
    return out


def _summarise(out: Path, manifest: Path, selected, prov, args, elapsed: float) -> Dict[str, object]:
    rows = []
    for line in manifest.read_text().splitlines() if manifest.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # a galaxy retried after an earlier failure appears twice in the append-only
    # manifest; the last line is its current state
    latest: Dict[int, Dict[str, object]] = {}
    for r in rows:
        try:
            latest[int(r["subhalo_id"])] = r
        except (KeyError, TypeError, ValueError):
            continue
    current = list(latest.values())
    validated = [r for r in current if r.get("validated")]
    failed = [r for r in current if not r.get("validated")]
    ids = [int(r["subhalo_id"]) for r in validated]
    dupes = len(ids) - len(set(ids))
    band_cov = {b: 0 for b in BANDS}
    view_cov = {v: 0 for v in VIEWS}
    cells = {v: {b: {"attenuated": 0, "nodust": 0} for b in BANDS} for v in VIEWS}
    archives: List[str] = []
    n_dup_products: List[int] = []
    malformed_total = 0
    full_records: List[Dict[str, object]] = []
    for sid in [int(k) for k in latest]:
        path = out / "galaxies" / f"{sid}.json"
        if path.exists():
            try:
                full_records.append(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue
    for sid in ids:
        path = out / "galaxies" / f"{sid}.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        comp = (rec.get("dr2") or {}).get("band_view_completeness") or {}
        dr2_rec = rec.get("dr2") or {}
        if dr2_rec.get("archive_sha256"):
            archives.append(str(dr2_rec["archive_sha256"]))
        classes = dr2_rec.get("member_classes") or {}
        if classes:
            # the archives carry each product twice (TNG<id>_ and TNG0<id>_); the
            # member classes are already in every record, so the duplication is
            # measured from evidence rather than re-read from the archives
            n_dup_products.append(sum(1 for c in classes.values() if c > 1))
        malformed_total += len(dr2_rec.get("malformed") or [])
        for v in VIEWS:
            for b in BANDS:
                cell = comp.get(v, {}).get(b, {}) or {}
                for variant in ("attenuated", "nodust"):
                    if cell.get(variant):
                        cells[v][b][variant] += 1
        for v in VIEWS:
            if any(comp.get(v, {}).get(b, {}).get("attenuated") for b in BANDS):
                view_cov[v] += 1
        for b in BANDS:
            if any(comp.get(v, {}).get(b, {}).get("attenuated") for v in VIEWS):
                band_cov[b] += 1
    return {
        "schema": "galfold.cohort128.summary/v1",
        "requested_count": args.count,
        "selection": {"policy": SELECTION_POLICY, "seed": SELECTION_SEED,
                      "selected": len(selected), "reserved_excluded": len(RESERVED)},
        "catalogue": prov,
        "counts": {"candidates": len(selected), "attempted": len(current),
                   "attempts_total": len(rows),
                   "acquired_and_validated": len(validated),
                   "incomplete_or_failed": len(failed),
                   "duplicate_validated_ids": dupes,
                   "distinct_validated": len(set(ids))},
        "completeness": {"band_present_any_view": band_cov, "view_present_any_band": view_cov,
                         "band_by_view": cells,
                         "definition": ("counts of validated galaxies whose archive carries the "
                                        "product; attenuated and dust-free are counted separately, "
                                        "and an absent product is 0 here, never a zero-filled image")},
        "identity": {"distinct_archive_sha256": len(set(archives)),
                     "n_archives_hashed": len(archives),
                     "member_classes_duplicated_median":
                         (sorted(n_dup_products)[len(n_dup_products) // 2] if n_dup_products else None),
                     "malformed_members_total": malformed_total,
                     "snapshots": sorted({int(r.get("snapshot") or 0) for r in current})},
        "budget": {"max_gb": args.max_gb,
                   "raw_bytes_downloaded": int(sum(int(r.get("raw_peak_bytes") or 0) for r in rows)),
                   "storage_projection_128": storage_projection(128)},
        "cost": {
            "acquisition_seconds_total": round(sum(float(r.get("duration_s") or 0)
                                                   for r in current), 1),
            "raw_peak_bytes_median": _median([r.get("raw_peak_bytes") for r in current]),
            "raw_peak_bytes_max": max([int(r.get("raw_peak_bytes") or 0) for r in current],
                                      default=None),
            "archive_bytes_median": _median([(r.get("dr2") or {}).get("archive_bytes")
                                             for r in full_records]),
            "note": ("peak disk per galaxy stays near one raw unit because raw bytes are "
                     "deleted in a finally-block; the cumulative figure is network volume, "
                     "not resident storage"),
        },
        "elapsed_s": round(elapsed, 1),
        "elapsed_s_scope": "this invocation only, not the whole campaign",
        "per_galaxy_seconds_median": (sorted(float(r.get("duration_s") or 0) for r in rows)[len(rows) // 2]
                                      if rows else None),
        "qa": _qa_aggregates(full_records),
        "reserved_camera_audit_ids": sorted(RESERVED),
        "note": ("the headline count is distinct, validated galaxies; a run that exhausts its "
                 "budget reports the count it achieved rather than the count it intended"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
