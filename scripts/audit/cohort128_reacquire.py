"""Bounded independent re-acquisition audit of Cohort-128.

The acquisition deleted every raw product after ingesting it, so the committed
records cannot be checked against their sources offline. This module re-downloads a
small, deterministically chosen sample and re-derives the audited quantities with
its own code. It is **not** the producer: no function from
``scripts/data/cohort128.py`` or ``scripts/audit/r2_stage3_orchestrator.py`` is used
for any scientific calculation. Only the product-URL construction and the HTTP
download helper from :mod:`galfold.cohort` are reused, because re-implementing a
signed product URL would add risk without adding evidence.

For each sampled galaxy it checks, from raw bytes:

1. archive identity - the DR2 tarball's sha256 must equal the recorded checksum;
2. DR2 inventory - member classes, 5 bands x 5 views x 2 dust treatments, 800x800,
   units, absence of CTYPE, and the published stellar-mass maps;
3. particle reference - header-derived units, genuine (`SFT>0`) vs wind (`SFT<=0`)
   counts and masses, periodic wrapping, SubhaloPos centring;
4. catalogue reconciliation - the genuine stellar mass against the cutout metadata;
5. projection - an independent CIC map per view from the recorded line of sight,
   compared with the published stellar-mass map under all eight dihedral
   transforms, so the frozen x-mirror claim is tested without the producer's
   projection code.

Usage::

    python scripts/audit/cohort128_reacquire.py --count 12 --seed 20261227
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BANDS = ("u", "g", "r", "i", "z")
VIEWS = ("O1", "O2", "O3", "O4", "O5")
N_PIX = 800
PIXEL_KPC = 0.1
OUT_PIX = 80


# ------------------------------------------------------------------ utilities
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_member(name: str) -> Optional[Dict[str, object]]:
    """Independent filename classification: product, view, band, dust treatment."""
    base = Path(name).name
    lower = base.lower()
    if not lower.endswith((".fits", ".fit")):
        return None
    stem = lower[:-5]
    tokens = stem.replace("tng0", "tng").split("_")
    product = "unknown"
    if "stellarmass" in stem:
        product = "stellar_mass_map"
    elif "gasmass" in stem:
        product = "gas_mass_map"
    elif "sfr" in stem:
        product = "sfr_map"
    elif any(b in tokens for b in BANDS):
        product = "broadband_intensity"
    view = next((v for v in VIEWS if v.lower() in tokens), None)
    band = next((b for b in BANDS if b in tokens), None)
    nodust = "nodust" in stem
    return {"member": base, "product": product, "view": view, "band": band, "nodust": nodust}


def downsample_to(image, size: int):
    """Block-average to exactly ``size`` x ``size``; the target, never a block size."""
    import numpy as np

    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"expected 2-D, got {image.shape}")
    if size <= 0 or image.shape[0] % size or image.shape[1] % size:
        raise ValueError(f"{image.shape} cannot be averaged to {size}")
    block = image.shape[0] // size
    out = image.reshape(size, block, size, block).mean(axis=(1, 3))
    if out.shape != (size, size):
        raise ValueError("downsample contract violated")
    return out


def dihedral_maps(image):
    """The eight dihedral readings of a 2-D map, labelled by their operation."""
    import numpy as np

    image = np.asarray(image, float)
    return {
        "identity": image,
        "mirror_x": image[:, ::-1],
        "mirror_y": image[::-1, :],
        "rotate_180": image[::-1, ::-1],
        "transpose": image.T,
        "transpose_mirror_x": image.T[:, ::-1],
        "transpose_mirror_y": image.T[::-1, :],
        "anti_transpose": image[::-1, ::-1].T,
    }


def pearson(a, b) -> Optional[float]:
    import numpy as np

    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 100 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


def cic_map(u, v, mass, out_pix: int, fov_kpc: float):
    """Cloud-in-cell deposition, written here rather than imported."""
    import numpy as np

    u = np.asarray(u, float)
    v = np.asarray(v, float)
    mass = np.asarray(mass, float)
    if not (u.shape == v.shape == mass.shape):
        raise ValueError(f"projection arrays disagree: u{u.shape} v{v.shape} mass{mass.shape}")
    grid = np.zeros((out_pix, out_pix), dtype=float)
    x = (u / fov_kpc + 0.5) * out_pix - 0.5
    y = (v / fov_kpc + 0.5) * out_pix - 0.5
    inside = (x >= -1) & (x <= out_pix) & (y >= -1) & (y <= out_pix)
    x, y, mass = x[inside], y[inside], mass[inside]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0
    for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        good = (xi >= 0) & (xi < out_pix) & (yi >= 0) & (yi < out_pix)
        np.add.at(grid, (yi[good], xi[good]), (mass * weight)[good])
    return grid, float(mass.sum()), float(grid.sum())


def fetch_subhalo(sid: int) -> Dict[str, object]:
    """Independent subhalo metadata: position and catalogue masses from the API."""
    import urllib.error
    import urllib.request

    from galfold.cohort import API, RUN, SNAPSHOT

    url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/"
    key = os.environ.get("TNG_API_KEY", "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"api-key": key}),
                                    timeout=300) as handle:
            meta = json.loads(handle.read().decode())
        return {"ok": True, "id": meta.get("id"), "snap": meta.get("snap"),
                "pos": [meta.get("pos_x"), meta.get("pos_y"), meta.get("pos_z")],
                "mass_stars": meta.get("mass_stars"), "windmass": meta.get("windmass"),
                "mass_gas": meta.get("mass_gas"), "url": url}
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        secret = os.environ.get("TNG_API_KEY", "")
        if secret and len(secret) > 6:
            text = text.replace(secret, "<redacted>")
        return {"ok": False, "error": f"{type(exc).__name__}: {text[:200]}", "url": url}


# ------------------------------------------------------- sample construction
def choose_sample(split: Dict, count_per_partition: int, seed: int) -> Dict[str, object]:
    """Deterministic sample, balanced across partitions and reported by tercile."""
    sample: Dict[str, List[int]] = {}
    for name in ("train", "val", "test"):
        ids = list(split["partitions"][name]["subhalo_ids"])
        ranked = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        sample[name] = sorted(ranked[:count_per_partition])
    return {"seed": seed, "per_partition": count_per_partition, "sample": sample}



# ------------------------------------------------------ selection reproduction
def verify_selection(selection: Dict, out_dir: Path) -> Dict:
    """Re-fetch the catalogue and re-derive the selection independently.

    The committed selection claims to be deterministic and to be driven only by
    catalogue metadata. Both claims are testable: fetch the published catalogue,
    parse it here, apply the documented policy here, and compare the ids.
    """
    import urllib.request

    from galfold.cohort import CATALOGUE_URL

    text = None
    errors = []
    try:
        with urllib.request.urlopen(urllib.request.Request(CATALOGUE_URL), timeout=120) as handle:
            text = handle.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"catalogue fetch failed: {type(exc).__name__}: {exc}")
    if text is None:
        return {"schema": "galfold.cohort128_forensic.selection_reproduction/v1",
                "verified": False, "errors": errors}

    digest = hashlib.sha256(text.encode()).hexdigest()
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if not parts[0].isdigit():
            continue
        rows.append({"subhalo_id": int(parts[0]),
                     "stellar_mass": float(parts[1]) if len(parts) > 1 else float("nan"),
                     "gas_mass": float(parts[2]) if len(parts) > 2 else float("nan"),
                     "dm_mass": float(parts[3]) if len(parts) > 3 else float("nan"),
                     "sfr": float(parts[4]) if len(parts) > 4 else float("nan")})

    reserved = set(int(r) for r in selection.get("reserved_camera_audit_ids") or ())
    count = int(selection.get("selected_count") or 128)
    usable = [r for r in rows if r.get("stellar_mass", 0) > 0 and r["subhalo_id"] not in reserved]
    usable.sort(key=lambda r: (r["stellar_mass"], r["subhalo_id"]))
    n = len(usable)
    base, remainder = divmod(count, 3)
    ids: List[int] = []
    per_tercile: Dict[str, List[int]] = {}
    endpoints = 0
    for t in range(3):
        lo, hi = (n * t) // 3, (n * (t + 1)) // 3
        block = usable[lo:hi]
        want = base + (1 if t < remainder else 0)
        if want <= 0 or not block:
            continue
        span = len(block) - 1
        picks = sorted({min(max(int(round(i * span / (want - 1))), 0), span)
                        for i in range(want)}) if want > 1 else [len(block) // 2]
        chosen = [block[p]["subhalo_id"] for p in picks]
        endpoints += sum(1 for p in picks if p in (0, span))
        per_tercile[str(t + 1)] = chosen
        ids.extend(chosen)
    ids = sorted(ids)
    committed = sorted(int(r["subhalo_id"]) for r in selection["selected"])
    committed_sha = hashlib.sha256(",".join(str(i) for i in committed).encode()).hexdigest()
    recomputed_sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()

    # is the recorded seed capable of changing the selection at all?
    seed_effect = "not used by the selection algorithm; the result depends only on the catalogue"
    result = {
        "schema": "galfold.cohort128_forensic.selection_reproduction/v1",
        "verified": ids == committed,
        "catalogue": {"url": CATALOGUE_URL, "bytes": len(text.encode()), "sha256": digest,
                      "recorded": selection.get("catalogue"),
                      "bytes_match": len(text.encode()) == (selection.get("catalogue") or {}).get("bytes"),
                      "sha256_match": digest == (selection.get("catalogue") or {}).get("sha256")},
        "n_rows_parsed": len(rows),
        "n_usable_after_exclusions": n,
        "n_reserved_excluded": len(reserved),
        "reserved_present_in_catalogue": sorted(reserved & {r["subhalo_id"] for r in rows}),
        "reserved_selected": sorted(set(committed) & reserved),
        "recomputed_ids": ids,
        "per_tercile_recomputed": per_tercile,
        "committed_sha256": committed_sha,
        "recomputed_sha256": recomputed_sha,
        "ids_identical": ids == committed,
        "selection_seed": selection.get("seed"),
        "seed_effect": seed_effect,
        "endpoint_positions_selected": endpoints,
        "policy_claim": selection.get("policy"),
        "policy_observed": ("evenly spaced positions across each tercile including both "
                            "endpoints; the recorded seed does not enter the algorithm"),
        "policy_discrepancy": (
            "the recorded policy says 'interior quantiles' and that the seed breaks rounding "
            "ties, but the position formula anchors at positions 0 and n-1 and uses no seed"),
    }
    (out_dir / "selection_reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# --------------------------------------------------------------- per galaxy
def audit_one(sid: int, record: Dict, work: Path, fov_kpc: float) -> Dict:
    import numpy as np
    from galfold.cohort import download, product_url
    from astropy.io import fits
    import h5py

    t0 = time.time()
    out: Dict[str, object] = {"subhalo_id": sid, "checks": {}, "duration_s": None,
                              "errors": []}
    cutout = work / f"cutout_{sid}.hdf5"
    atlas = work / f"atlas_{sid}.tar.gz"
    try:
        # ---------------- particle reference from raw bytes ----------------
        dl = download(product_url(sid, "cutout"), cutout, retries=3, timeout=3600)
        out["cutout_download"] = {k: dl.get(k) for k in ("status", "bytes", "sha256", "attempts")}
        with h5py.File(cutout, "r") as handle:
            if "PartType4" not in handle:
                out["errors"].append(f"no PartType4; top-level={list(handle)}")
                return out
            group = handle["PartType4"]
            header = handle["Header"] if "Header" in handle else handle
            attrs = {
                "HubbleParam": float(header.attrs.get("HubbleParam", 0.6774)),
                "Time": float(header.attrs.get("Time", 1.0)),
                "BoxSize": float(header.attrs.get("BoxSize", 0.0)),
                "Mass_Unit": float(header.attrs.get("Mass_Unit", 1e10)),
                "Redshift": float(header.attrs.get("Redshift", 0.0)),
            }
            attrs_present = {k: bool(k in header.attrs) for k in
                             ("HubbleParam", "Time", "BoxSize", "Mass_Unit", "Redshift")}
            similar = str(header.attrs.get("MassInMsun", ""))
            pos = np.asarray(group["Coordinates"], dtype=np.float64)
            mass_code = np.asarray(group["Masses"], dtype=np.float64)
            sft = np.asarray(group["GFM_StellarFormationTime"], dtype=np.float64)
            pids = np.asarray(group["ParticleIDs"], dtype=np.int64)
            sub_pos = None
            for key in ("SubhaloPos", "SubhaloPosTarget"):
                if key in header.attrs:
                    sub_pos = np.asarray(header.attrs[key], dtype=float)
                    break
        meta = fetch_subhalo(sid)
        out["subhalo_metadata"] = {k: meta.get(k) for k in ("ok", "id", "snap", "error")}
        h = attrs["HubbleParam"]
        a = attrs["Time"]
        box_ckpch = attrs["BoxSize"]
        box_kpc = box_ckpch / h * a
        mass_msun = mass_code * attrs["Mass_Unit"] / h
        genuine = sft > 0
        wind = ~genuine
        out["particles"] = {
            "header": {"hubble": h, "scale_factor": a, "box_ckpch": box_ckpch,
                       "box_kpc": box_kpc, "mass_unit": attrs["Mass_Unit"],
                       "redshift": attrs["Redshift"], "mass_in_msun_attr": similar,
                       "attrs_present_in_source": attrs_present},
            "n_total": int(pos.shape[0]),
            "n_genuine": int(genuine.sum()),
            "n_wind": int(wind.sum()),
            "genuine_mass_msun": float(mass_msun[genuine].sum()),
            "wind_mass_msun": float(mass_msun[wind].sum()),
            "sft_min": float(sft.min()), "sft_max": float(sft.max()),
            "particle_ids_unique": bool(len(np.unique(pids)) == pids.size),
            "box_kpc_from_header": box_kpc,
        }
        # frozen unit conventions, applied independently
        coords_kpc = pos / h * a
        if not sub_pos and meta.get("ok") and all(meta.get("pos") or []):
            sub_pos = np.asarray(meta["pos"], dtype=float)
            out["particles"]["origin_source"] = "API subhalo metadata (pos_x, pos_y, pos_z)"
        if sub_pos is not None:
            centre = sub_pos / h * a
            rel = coords_kpc - centre
            rel = (rel + box_kpc / 2.0) % box_kpc - box_kpc / 2.0
            out["particles"]["periodic_wrap_max_kpc"] = float(np.abs(rel).max())
            out["particles"]["half_box_kpc"] = box_kpc / 2.0
            out["particles"]["wrap_within_half_box"] = bool(np.abs(rel).max() <= box_kpc / 2.0 + 1e-6)
            out["particles"]["wrap_checked"] = bool(sub_pos is not None)
            out["particles"]["centroid_offset_kpc"] = float(
                np.linalg.norm(rel[genuine].mean(axis=0))) if genuine.any() else None
        else:
            rel = coords_kpc - coords_kpc[genuine].mean(axis=0)
            out["errors"].append("SubhaloPos not found in Header attrs; centroid used instead")

        # compare with the record's populations
        rec_pop = ((record.get("particle") or {}).get("populations") or {})
        rec_b = rec_pop.get("B_stars") or {}
        rec_c = rec_pop.get("C_wind") or {}
        out["checks"]["genuine_count_matches_record"] = (rec_b.get("n") == int(genuine.sum()))
        out["checks"]["wind_count_matches_record"] = (rec_c.get("n") == int(wind.sum()))
        if rec_b.get("mass_msun"):
            out["checks"]["genuine_mass_rel_diff"] = abs(
                float(mass_msun[genuine].sum()) - float(rec_b["mass_msun"])) / float(rec_b["mass_msun"])
        if rec_c.get("mass_msun"):
            out["checks"]["wind_mass_rel_diff"] = abs(
                float(mass_msun[wind].sum()) - float(rec_c["mass_msun"])) / max(
                    1.0, float(rec_c["mass_msun"]))

        # catalogue reconciliation: independently from the API, and against the record
        cat = ((record.get("particle") or {}).get("catalogue") or {}).get("mass_stars_msun")
        if cat:
            out["checks"]["catalogue_stellar_ppm"] = abs(
                float(mass_msun[genuine].sum()) - float(cat)) / float(cat) * 1e6
        if meta.get("ok") and meta.get("mass_stars"):
            api_star = float(meta["mass_stars"]) * attrs["Mass_Unit"] / h
            out["checks"]["api_mass_stars_msun"] = api_star
            out["checks"]["api_stellar_ppm"] = abs(
                float(mass_msun[genuine].sum()) - api_star) / api_star * 1e6
            out["checks"]["api_id_matches"] = (meta.get("id") == sid)
            out["checks"]["api_snapshot"] = meta.get("snap")
            if meta.get("windmass") is not None:
                api_wind = float(meta["windmass"]) * attrs["Mass_Unit"] / h
                out["checks"]["api_wind_msun"] = api_wind
                out["checks"]["api_wind_ratio"] = (float(mass_msun[wind].sum()) / api_wind
                                                   if api_wind else None)

        # ---------------- DR2 archive ----------------
        dl = download(product_url(sid, "atlas"), atlas, retries=3, timeout=3600)
        out["atlas_download"] = {k: dl.get(k) for k in ("status", "bytes", "sha256", "attempts")}
        archive_sha = sha256_file(atlas)
        recorded_sha = (record.get("dr2") or {}).get("archive_sha256")
        out["archive"] = {"bytes": atlas.stat().st_size, "sha256": archive_sha,
                          "recorded_sha256": recorded_sha,
                          "sha256_matches_record": archive_sha == recorded_sha,
                          "bytes_match_record": atlas.stat().st_size == (record.get("dr2") or {}).get("archive_bytes")}
        classes: Dict[str, int] = {}
        shapes = set()
        units = set()
        ctype_seen = False
        smass_maps: Dict[str, Dict[str, object]] = {}
        with tarfile.open(atlas, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                cls = classify_member(member.name)
                if not cls:
                    continue
                key = f"{cls['product']}|{cls['view']}|{cls['band']}|{'nodust' if cls['nodust'] else 'attenuated'}"
                classes[key] = classes.get(key, 0) + 1
                if not member.name.lower().endswith((".fits", ".fit")):
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                blob = handle.read()
                try:
                    with fits.open(io.BytesIO(blob), memmap=False) as hdul:
                        data, header = None, None
                        for hdu in hdul:
                            if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) == 2:
                                data, header = np.asarray(hdu.data, float), hdu.header
                                break
                        if data is None:
                            continue
                        shapes.add(tuple(data.shape))
                        if header.get("BUNIT"):
                            units.add(str(header["BUNIT"]).strip())
                        if header.get("CTYPE1") or header.get("CTYPE2"):
                            ctype_seen = True
                        if cls["product"] == "stellar_mass_map" and cls["view"] and cls["view"] not in smass_maps:
                            smass_maps[cls["view"]] = {"data": data, "bunit": header.get("BUNIT")}
                except Exception as exc:  # noqa: BLE001
                    out["errors"].append(f"fits {member.name}: {type(exc).__name__}: {exc}")
        covered = {v: {b: [False, False] for b in BANDS} for v in VIEWS}
        for key in classes:
            product, view, band, dust = key.split("|")
            if product != "broadband_intensity" or view not in covered or band not in BANDS:
                continue
            covered[view][band][1 if dust == "nodust" else 0] = True
        missing = [f"{v}:{b}:{'nodust' if k else 'att'}"
                   for v in VIEWS for b in BANDS for k in (0, 1)
                   if not covered[v][b][k]]
        out["dr2"] = {
            "member_classes": len(classes),
            "duplicated_classes": sum(1 for c in classes.values() if c > 1),
            "shapes": [list(s) for s in shapes],
            "units": sorted(units),
            "ctype_present": ctype_seen,
            "missing_band_view_dust_cells": missing,
            "n_missing_cells": len(missing),
            "stellar_mass_views": sorted(smass_maps),
            "intensity_unit_is_MJy_sr": "MJy/sr" in units,
            "stellar_mass_unit": sorted({str(v["bunit"]) for v in smass_maps.values() if v["bunit"]}),
        }
        out["checks"]["dr2_all_50_cells_present"] = len(missing) == 0
        out["checks"]["dr2_shapes_800"] = shapes == {(800, 800)}
        out["checks"]["dr2_no_ctype"] = not ctype_seen

        # ---------------- independent projection ----------------
        views = ((record.get("particle") or {}).get("views") or {})
        cross = {}
        matrices = {}
        for view in VIEWS:
            entry = views.get(view) or {}
            matrix = entry.get("projection_matrix")
            published = smass_maps.get(view)
            if matrix is None or published is None:
                continue
            matrix = np.asarray(matrix, dtype=float)
            if matrix.shape != (3, 3):
                continue
            # genuine particles only: the reference is the stellar mass, not the wind
            u = rel[genuine] @ matrix[0]
            v = rel[genuine] @ matrix[1]
            grid, mass_in, mass_deposited = cic_map(u, v, mass_msun[genuine], OUT_PIX, fov_kpc)
            if grid.sum() == 0:
                continue
            pub = downsample_to(published["data"], OUT_PIX)
            variants = {name: pearson(img, pub) for name, img in dihedral_maps(grid).items()}
            best = max((k for k in variants if variants[k] is not None),
                       key=lambda k: variants[k], default=None)
            cross[view] = {
                "corr_by_transform": variants,
                "best_transform": best,
                "best_corr": variants.get(best) if best else None,
                "mass_in_aperture_msun": mass_in,
                "mass_deposited_msun": mass_deposited,
                "recorded_corr_xmirror": (record.get("cross_pipeline") or {}).get(view, {}).get("corr_xmirror"),
                "published_bunit": published["bunit"],
            }
            matrices[view] = matrix.tolist()
        out["projection"] = cross
        xm = [c["corr_by_transform"].get("mirror_x") for c in cross.values()]
        out["checks"]["independent_projection_mirror_x_min_corr"] = min(
            [x for x in xm if x is not None], default=None)
        out["checks"]["best_transform_is_mirror_x_everywhere"] = bool(
            cross and all(c["best_transform"] == "mirror_x" for c in cross.values()))
        out["validated"] = bool(
            out["archive"].get("sha256_matches_record")
            and out["checks"].get("dr2_all_50_cells_present")
            and out["checks"].get("genuine_count_matches_record")
            and out["checks"].get("wind_count_matches_record")
        )
        return out
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"{type(exc).__name__}: {exc}")
        out["traceback"] = traceback.format_exc()[-1200:]
        return out
    finally:
        out["duration_s"] = round(time.time() - t0, 1)
        for path in (cutout, atlas):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Bounded re-acquisition audit of Cohort-128")
    ap.add_argument("--count", type=int, default=4, help="galaxies per partition")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--evidence", type=Path, default=Path("docs/evidence/cohort128"))
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/cohort128_forensic"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/cohort128_forensic_work"))
    ap.add_argument("--fov-kpc", type=float, default=N_PIX * PIXEL_KPC)
    ap.add_argument("--verify-selection", action="store_true",
                    help="re-fetch the catalogue and re-derive the selection")
    ap.add_argument("--selection-only", action="store_true",
                    help="stop after the selection reproduction")
    args = ap.parse_args(argv)

    # the selection reproduction uses only the public catalogue, so it must run
    # even when no TNG credential is present; the key is required only to re-acquire
    selection = json.loads((args.evidence / "selection.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    selection_result = None
    if args.verify_selection:
        selection_result = verify_selection(selection, args.out)
        print(json.dumps({k: selection_result.get(k) for k in
                          ("verified", "ids_identical", "n_rows_parsed",
                           "endpoint_positions_selected", "policy_discrepancy")}, indent=1))
        if args.selection_only:
            return 0
    if not os.environ.get("TNG_API_KEY"):
        print("::error::TNG_API_KEY is not set; cannot re-acquire", file=sys.stderr)
        return 2

    split = json.loads((args.evidence / "split.json").read_text())
    sample = choose_sample(split, args.count, args.seed)
    args.work.mkdir(parents=True, exist_ok=True)
    (args.out / "reacquisition").mkdir(parents=True, exist_ok=True)

    results = []
    for partition, ids in sample["sample"].items():
        for sid in ids:
            record_path = args.evidence / "galaxies" / f"{sid}.json"
            if not record_path.exists():
                results.append({"subhalo_id": sid, "partition": partition,
                                "errors": ["record missing"], "validated": False})
                continue
            record = json.loads(record_path.read_text())
            print(f"[{partition}] {sid}: re-acquiring", flush=True)
            result = audit_one(sid, record, args.work, args.fov_kpc)
            result["partition"] = partition
            result["mass_tercile"] = (record.get("selection") or {}).get("mass_tercile")
            (args.out / "reacquisition" / f"{sid}.json").write_text(
                json.dumps(result, indent=2) + "\n")
            print(f"[{partition}] {sid}: validated={result.get('validated')} "
                  f"errors={len(result.get('errors') or [])} ({result.get('duration_s')}s)",
                  flush=True)
            results.append(result)

    n_ok = sum(1 for r in results if r.get("validated"))
    archives_ok = sum(1 for r in results if (r.get("archive") or {}).get("sha256_matches_record"))
    mirror_ok = sum(1 for r in results if (r.get("checks") or {}).get("best_transform_is_mirror_x_everywhere"))
    summary = {
        "schema": "galfold.cohort128_forensic.reacquisition/v1",
        "sample": sample,
        "n_requested": sum(len(v) for v in sample["sample"].values()),
        "n_processed": len(results),
        "n_validated": n_ok,
        "n_archive_sha256_matched": archives_ok,
        "n_mirror_x_dominant": mirror_ok,
        "partitions": {p: sorted(sample["sample"][p]) for p in sample["sample"]},
        "terciles": sorted({str(r.get("mass_tercile")) for r in results}),
        "all_errors": {str(r["subhalo_id"]): r.get("errors") for r in results if r.get("errors")},
        "checks": {
            str(r["subhalo_id"]): (r.get("checks") or {}) for r in results
        },
        "per_galaxy_files": "reacquisition/<subhalo_id>.json",
        "method": ("independent re-derivation: no producer function is called for any "
                   "scientific quantity; product URLs and the HTTP download helper are reused"),
    }
    (args.out / "reacquisition_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_requested", "n_processed", "n_validated",
                                              "n_archive_sha256_matched", "n_mirror_x_dominant")},
                     indent=1))
    return 0 if n_ok == summary["n_requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
