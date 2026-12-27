"""Domain and resolution audit over the supplied TNG/DR2 source data.

Two entry points:

``--stage select``   writes ``sample_selection.json`` from committed evidence only. The
                     resolution sample and the held-out view-validation sample are fixed here,
                     *before* any new diagnostic is computed, so the sample cannot drift.
``--stage raw``      re-acquires the selected galaxies, and for each one measures the spatial
                     domain (cube, inscribed sphere, truncated prism, image aperture), the
                     per-view aperture/cube correspondence, and a resolution study at
                     64/96/128 voxels (256 reference for a pre-declared subset).

The script never writes a production dataset, never renormalises a target, and never chooses a
domain per galaxy to maximise retained mass.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

from galfold import cohort_contract as CC  # noqa: E402
import spatial_domain as SD  # noqa: E402
import resolution_study as RS  # noqa: E402
import view_geometry as VG  # noqa: E402

EVIDENCE = REPO / "docs" / "evidence" / "view_domain_resolution"
COHORT = REPO / "docs" / "evidence" / "cohort128"
LOADER = REPO / "docs" / "evidence" / "cohort128_loader"
REACQ = REPO / "docs" / "evidence" / "cohort128_forensic" / "reacquisition"
VIEWS = tuple(CC.VIEWS)
BANDS = tuple(CC.BANDS)
SEED = 2027
RESOLUTIONS = (64, 96, 128)
REFERENCE = 256
REFERENCE_SUBSET = 4
QUANTILES_TRAIN = (0.10, 0.28, 0.46, 0.64, 0.82, 0.97)
QUANTILES_SMALL = (0.20, 0.50, 0.80)


# ------------------------------------------------------------------ selection
def cohort_evidence() -> Dict[int, Dict]:
    audit = json.loads((LOADER / "particle_target_audit.json").read_text())
    out = {}
    for row in audit["per_galaxy"]:
        out[int(row["galaxy_id"])] = {
            "partition": row["partition"],
            "genuine_mass_msun": row["genuine_mass_msun"],
            "out_of_domain_fraction": row["out_of_domain_fraction"],
            "target_sum_msun": row["target_sum_msun"],
            "relative_conservation_residual": row["relative_conservation_residual"],
        }
    for path in (COHORT / "galaxies").glob("*.json"):
        record = json.loads(path.read_text())
        sid = int(record["subhalo_id"])
        if sid in out:
            selection = record.get("selection") or {}
            out[sid]["stellar_mass_catalogue"] = selection.get("stellar_mass_catalogue")
            out[sid]["mass_tercile"] = selection.get("mass_tercile")
            out[sid]["dr2_archive_sha256"] = (record.get("dr2") or {}).get("archive_sha256")
    return out


def already_reacquired() -> Dict[int, str]:
    if not REACQ.exists():
        return {}
    return {int(p.stem.split("_")[-1]): p.name for p in REACQ.glob("*.json")}


def select(evidence: Dict[int, Dict], reacquired: Dict[int, str]) -> Dict[str, object]:
    split = CC.load_canonical_split(COHORT / "split.json", expected_counts=CC.EXPECTED_COUNTS)
    pool = {sid: row for sid, row in evidence.items() if sid not in reacquired}
    for sid in pool:
        pool[sid]["cadence"] = hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()

    def pick(partition: str, quantiles: Sequence[float]) -> List[int]:
        ids = [sid for sid, row in pool.items() if row["partition"] == partition]
        ids.sort(key=lambda s: (pool[s]["stellar_mass_catalogue"] or 0.0, s))
        chosen = []
        for q in quantiles:
            index = min(len(ids) - 1, int(round(q * (len(ids) - 1))))
            candidate = ids[index]
            while candidate in chosen and index < len(ids) - 1:
                index += 1
                candidate = ids[index]
            chosen.append(candidate)
        return chosen

    view_validation = []
    for partition, quantiles in (("train", QUANTILES_TRAIN), ("val", QUANTILES_SMALL),
                                 ("test", QUANTILES_SMALL)):
        for sid in pick(partition, quantiles):
            view_validation.append({"galaxy_id": sid, "partition": partition,
                                    "role": "view_validation"})

    selected = {row["galaxy_id"] for row in view_validation}
    order = sorted((sid for sid in pool if sid not in selected),
                   key=lambda s: -pool[s]["out_of_domain_fraction"])
    domain_extra = [{"galaxy_id": sid, "partition": pool[sid]["partition"],
                     "role": "domain_extreme_high"}
                    for sid in order[:6]]
    domain_extra += [{"galaxy_id": sid, "partition": pool[sid]["partition"],
                      "role": "domain_extreme_low"} for sid in order[-2:]]

    galaxies = view_validation + domain_extra
    ids = [row["galaxy_id"] for row in galaxies]
    if len(ids) != len(set(ids)):
        raise RuntimeError("selection contains duplicates")

    resolution = sorted(({"galaxy_id": sid, "partition": pool[sid]["partition"],
                          "stellar_mass_msun": pool[sid]["stellar_mass_catalogue"],
                          "out_of_domain_fraction": pool[sid]["out_of_domain_fraction"]}
                         for sid in ids), key=lambda r: r["galaxy_id"])
    reference_ids = sorted(ids, key=lambda s: (pool[s]["stellar_mass_catalogue"] or 0.0, s))
    step = max(1, len(reference_ids) // REFERENCE_SUBSET)
    reference_subset = reference_ids[::step][:REFERENCE_SUBSET]

    return {
        "schema": "galfold.view_domain_resolution.sample_selection/v1",
        "seed": SEED,
        "rule": {
            "pool": "Cohort-128 minus the 12 galaxies already re-acquired (independent fresh "
                    "evidence), which are excluded so the new diagnostics are not tuned on "
                    "previously inspected data",
            "view_validation": "per partition, rank by catalogue stellar mass and take fixed "
                               "quantile positions (train 6, val 3, test 3): 12 galaxies",
            "domain": "add the 6 highest and 2 lowest out-of-domain fractions from the "
                      "committed loader audit (all-128 distribution) for the extreme-loss "
                      "analysis",
            "resolution": "the union of the above (>=16), fixed before any resolution grid "
                          "is computed; covers mass, retention and the worst-loss population",
            "reference_256": f"{REFERENCE_SUBSET} galaxies evenly spaced in stellar mass",
            "no_tuning": "no camera angle, sign, roll or matrix is fitted on these galaxies",
        },
        "n_galaxies": len(ids),
        "view_validation": view_validation,
        "domain_extremes": domain_extra,
        "resolution_sample": resolution,
        "reference_256": reference_subset,
        "resolutions": list(RESOLUTIONS),
        "evidence": {
            "stellar_mass_source": "docs/evidence/cohort128/galaxies/*.json selection",
            "retention_source": "docs/evidence/cohort128_loader/particle_target_audit.json",
            "excluded_reacquired": sorted(reacquired),
        },
    }


# ------------------------------------------------------------ cohort retention
def cohort_retention(evidence: Dict[int, Dict]) -> Dict[str, object]:
    fractions = np.array([row["out_of_domain_fraction"] for row in evidence.values()])
    masses = np.array([row["genuine_mass_msun"] for row in evidence.values()])
    points = (0, 5, 25, 50, 75, 95, 100)
    table = {f"p{p}": float(np.percentile(fractions, p)) for p in points}
    bands = {f"gt_{int(t * 100)}pct": int((fractions > t).sum()) for t in (0.01, 0.05, 0.10, 0.20)}
    lost = masses * fractions
    worst = sorted(evidence.items(), key=lambda kv: -kv[1]["out_of_domain_fraction"])[:8]
    return {
        "n_galaxies": len(fractions),
        "out_of_domain_fraction_quantiles": table,
        "out_of_domain_fraction_mean": float(fractions.mean()),
        "out_of_domain_fraction_std": float(fractions.std()),
        "population_counts": bands,
        "mass_weighted_out_of_domain_fraction": float(lost.sum() / masses.sum()),
        "worst": [{"galaxy_id": sid, "partition": row["partition"],
                   "out_of_domain_fraction": row["out_of_domain_fraction"],
                   "stellar_mass_msun": row.get("stellar_mass_catalogue"),
                   "genuine_mass_msun": row["genuine_mass_msun"]}
                  for sid, row in worst],
        "source": "docs/evidence/cohort128_loader/particle_target_audit.json",
    }


# ---------------------------------------------------------------- acquisition
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_subhalo_position(sid: int) -> Optional[List[float]]:
    """SubhaloPos from the API metadata when the cutout header does not carry it."""
    from galfold.cohort import API, RUN, SNAPSHOT

    url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/"
    key = __import__("os").environ.get("TNG_API_KEY", "")
    try:
        with urllib.request.urlopen(
                urllib.request.Request(url, headers={"api-key": key}), timeout=300) as handle:
            meta = json.loads(handle.read().decode())
    except Exception:  # noqa: BLE001
        return None
    pos = [meta.get("pos_x"), meta.get("pos_y"), meta.get("pos_z")]
    return pos if all(value is not None for value in pos) else None


def load_galaxy(sid: int, record: Dict, work: Path) -> Dict[str, object]:
    """Acquire the cutout and return in-memory physical coordinates and masses."""
    from galfold.cohort import download, product_url
    import h5py

    t0 = time.time()
    cutout = work / f"cutout_{sid}.hdf5"
    out: Dict[str, object] = {"subhalo_id": sid, "errors": []}
    last: Optional[Exception] = None
    for attempt in range(3):
        try:
            download(product_url(sid, "cutout"), cutout, retries=3, timeout=3600)
            last = None
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            cutout.unlink(missing_ok=True)
            time.sleep(15 * (attempt + 1))
    if last is not None:
        raise last
    with h5py.File(cutout, "r") as handle:
        group = handle["PartType4"]
        header = handle["Header"] if "Header" in handle else handle
        h = float(header.attrs.get("HubbleParam", 0.6774))
        a = float(header.attrs.get("Time", 1.0))
        box = float(header.attrs.get("BoxSize", 0.0)) / h * a
        mass_unit = float(header.attrs.get("Mass_Unit", 1e10))
        pos = np.asarray(group["Coordinates"], dtype=np.float64)
        mass_code = np.asarray(group["Masses"], dtype=np.float64)
        sft = np.asarray(group["GFM_StellarFormationTime"], dtype=np.float64)
        sub_pos = None
        for key in ("SubhaloPos", "SubhaloPosTarget"):
            if key in header.attrs:
                sub_pos = np.asarray(header.attrs[key], dtype=float)
                break
    if sub_pos is None:
        sub_pos = fetch_subhalo_position(sid)
        out["centering_source"] = "TNG API subhalo metadata (pos_x, pos_y, pos_z)"
    else:
        out["centering_source"] = "cutout header attribute SubhaloPos"
    if sub_pos is None:
        raise RuntimeError("no SubhaloPos in header or API metadata; the centring convention "
                           "is fixed and a centroid fallback is not permitted")
    centre = np.asarray(sub_pos, dtype=float) / h * a
    rel = pos / h * a - centre
    rel = (rel + box / 2.0) % box - box / 2.0
    mass = mass_code * mass_unit / h
    genuine = sft > 0
    energy = float(np.abs(rel).max())
    out.update({
        "cutout_bytes": cutout.stat().st_size,
        "cutout_sha256": sha256_file(cutout),
        "hubble": h, "scale_factor": a, "box_kpc": box,
        "n_total": int(pos.size // 3), "n_genuine": int(genuine.sum()),
        "genuine_mass_msun": float(mass[genuine].sum()),
        "centroid_offset_kpc": float(np.linalg.norm(rel[genuine].mean(axis=0))),
        "max_abs_rel_kpc": energy,
        "n_genuine_matches_record": (record.get("particle", {}).get("populations", {})
                                     .get("B_stars", {}).get("n") == int(genuine.sum())),
    })
    cutout.unlink(missing_ok=True)
    out["duration_s"] = round(time.time() - t0, 1)
    return {"meta": out, "rel": rel[genuine], "mass": mass[genuine], "rel_all": rel,
            "genuine": genuine}


def read_dr2_images(archive: Path, view: str, band: str = "r") -> Dict[str, np.ndarray]:
    """Load the attenuated and nodust SDSS images for one view from the atlas archive."""
    from astropy.io import fits

    found: Dict[str, np.ndarray] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name.lower()
            if not name.endswith((".fits", ".fit")):
                continue
            tokens = name[:-5].replace("tng0", "tng").split("_")
            if view.lower() not in tokens or band not in tokens:
                continue
            if "stellarmass" in name or "gasmass" in name or "sfr" in name:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            try:
                with fits.open(io.BytesIO(handle.read()), memmap=False) as hdul:
                    for hdu in hdul:
                        if getattr(hdu, "data", None) is not None and hdu.data.ndim == 2:
                            key = "nodust" if "nodust" in name else "attenuated"
                            data = np.asarray(hdu.data, float)
                            found.setdefault(key, data)
                            found[f"{key}_bunit"] = hdu.header.get("BUNIT", "")
                            found[f"{key}_shape"] = data.shape
                            break
            except Exception:  # noqa: BLE001
                continue
    return found


# ------------------------------------------------------------------- measures
def project_intrinsic(rel: np.ndarray, mass: np.ndarray, view: str,
                      out_pix: int = 800, fov_kpc: float = 80.0) -> np.ndarray:
    """Intrinsic stellar surface density of the same particles along a view axis."""
    camera = VG.to_camera(rel, view)
    u, v = camera[:, 0], camera[:, 1]      # kpc in the image plane, not pixels
    x = (u / fov_kpc + 0.5) * out_pix - 0.5
    y = (v / fov_kpc + 0.5) * out_pix - 0.5
    inside = (x >= -1) & (x <= out_pix) & (y >= -1) & (y <= out_pix)
    grid = np.zeros((out_pix, out_pix), dtype=float)
    x, y, m = x[inside], y[inside], mass[inside]
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        good = (xi >= 0) & (xi < out_pix) & (yi >= 0) & (yi < out_pix)
        np.add.at(grid, (yi[good], xi[good]), (m * weight)[good])
    return grid


def pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 100 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


def azimuthal_power(image: np.ndarray, m: int = 1) -> Dict[str, float]:
    image = np.asarray(image, float)
    n = image.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - (n - 1) / 2.0, y - (n - 1) / 2.0)
    theta = np.arctan2(y - (n - 1) / 2.0, x - (n - 1) / 2.0)
    mask = (r > 2) & (r < n * 0.45)
    total = image[mask].sum()
    if total <= 0:
        return {"m1_amplitude": None, "m1_phase_rad": None}
    complex_map = image[mask] * np.exp(-1j * m * theta[mask])
    return {"m1_amplitude": round(float(np.abs(complex_map.sum()) / total), 6),
            "m1_phase_rad": round(float(np.angle(complex_map.sum())), 6)}


def signed_asymmetry(image: np.ndarray) -> Dict[str, float]:
    """Flux difference between the two sides of the image centre, per axis."""
    image = np.asarray(image, float)
    n = image.shape[0]
    centre = (n - 1) // 2
    right = image[:, centre + 1:].sum()
    left = image[:, :centre].sum()
    top = image[:centre, :].sum()
    bottom = image[centre + 1:, :].sum()
    scale = max(image.sum(), 1e-30)
    return {"x_asymmetry": round(float((right - left) / scale), 6),
            "y_asymmetry": round(float((bottom - top) / scale), 6)}


def resolution_for(rel: np.ndarray, mass: np.ndarray, reference: bool,
                   resolutions: Sequence[int] = RESOLUTIONS) -> Dict[str, object]:
    direct = {}
    for n_vox in resolutions:
        grid, diagnostics = RS.deposit(rel, mass, n_vox)
        direct[n_vox] = {
            "conservation": {k: diagnostics[k] for k in
                             ("in_domain_mass_msun", "relative_conservation_residual",
                              "renormalised", "n_particles_in_domain")},
            "occupancy": RS.occupancy(grid),
            "half_mass_radius_kpc": RS.half_mass_radius(grid),
            "second_moments": RS.second_moments(grid),
            "m2": RS.m2_amplitude(grid),
            "profile": RS.radial_profile(grid),
            "checksum": RS.checksum(grid),
        }
    fine_n = REFERENCE if reference else max(resolutions)
    fine, fine_diag = RS.deposit(rel, mass, fine_n)
    comparisons = {}
    for n_vox in resolutions:
        direct_grid, _ = RS.deposit(rel, mass, n_vox)
        key = f"direct_{n_vox}_vs_downsampled_{fine_n}"
        comparisons[key] = RS.compare_direct_and_downsampled(direct_grid, fine, fine_n, n_vox)
        comparisons[key].update(
            RS.common_scale_difference(direct_grid, fine, n_vox, fine_n))
    return {
        "direct": {str(k): v for k, v in direct.items()},
        "reference_n": fine_n,
        "reference_checksum": RS.checksum(fine),
        "reference_half_mass_radius_kpc": RS.half_mass_radius(fine),
        "comparisons": comparisons,
        "consistent_domain": fine_diag["voxel_kpc"] * fine_n,
    }


def domain_for(rel: np.ndarray, mass: np.ndarray) -> Dict[str, object]:
    radius = np.linalg.norm(rel, axis=1)
    cube = SD.retention(rel, mass, SD.CUBE)
    sphere = SD.retention(rel, mass, SD.SPHERE)
    prism = {view: SD.retention(rel, mass, SD.PRISM, view=view) for view in VIEWS}
    aperture = {}
    for view in VIEWS:
        camera = VG.to_camera(rel, view)
        u, v = camera[:, 0], camera[:, 1]
        aperture[view] = {
            "aperture_correspondence": SD.aperture_correspondence(rel, mass, view,
                                                                 depth_kpc=SD.HALF_KPC),
            "cube_mass_inside_aperture_projection_fraction": float(
                mass[(np.abs(u) <= SD.HALF_KPC) & (np.abs(v) <= SD.HALF_KPC)].sum() / mass.sum()),
            "aperture_mass_inside_cube_fraction": float(
                mass[(np.abs(u) <= SD.HALF_KPC) & (np.abs(v) <= SD.HALF_KPC)
                     & SD.in_cube(rel)].sum() / max(
                         1e-12, mass[(np.abs(u) <= SD.HALF_KPC) & (np.abs(v) <= SD.HALF_KPC)].sum())),
            "projected_extent": SD.projected_extent_of_cube(view),
        }
    return {
        "cube": cube, "sphere": sphere, "prism": prism,
        "aperture": aperture,
        "particle_radius_kpc": {
            "min": float(radius.min()), "p5": float(np.percentile(radius, 5)),
            "p25": float(np.percentile(radius, 25)), "p50": float(np.percentile(radius, 50)),
            "p75": float(np.percentile(radius, 75)), "p95": float(np.percentile(radius, 95)),
            "p99": float(np.percentile(radius, 99)), "max": float(radius.max()),
        },
        "half_mass_radius_3d_kpc": SD.scale_radius_half_mass(rel, mass),
        "half_mass_radius_3d_kpc_of_in_cube": SD.scale_radius_half_mass(
            rel[SD.in_cube(rel)], mass[SD.in_cube(rel)]),
        "per_face_loss_fraction": {k: v for k, v in SD.face_losses(rel, mass).items()},
    }


def view_validation_for(rel: np.ndarray, mass: np.ndarray, sid: int, work: Path,
                        record: Dict) -> Dict[str, object]:
    from galfold.cohort import download, product_url

    atlas = work / f"atlas_{sid}.tar.gz"
    download(product_url(sid, "atlas"), atlas, retries=3, timeout=3600)
    digest = sha256_file(atlas)
    result = {"subhalo_id": sid, "atlas_bytes": atlas.stat().st_size,
              "atlas_sha256": digest,
              "atlas_sha256_matches_record":
                  digest == (record.get("dr2") or {}).get("archive_sha256"),
              "views": {}}
    for view in VIEWS:
        images = read_dr2_images(atlas, view)
        entry: Dict[str, object] = {"available": sorted(k for k in images if not k.endswith(
            ("bunit", "shape")))}
        intrinsic = project_intrinsic(rel, mass, view)
        # the stored input tensor is an 8x8 block mean of this native array (100 px, 0.8 kpc):
        # compare on that plane too, so the number the network actually sees is reported
        block = intrinsic.shape[0] // 100
        intrinsic_100 = intrinsic.reshape(100, block, 100, block).mean(axis=(1, 3))
        reference = images.get("attenuated")
        if reference is None:
            entry["status"] = "dr2 image missing"
            result["views"][view] = entry
            continue
        reference = np.asarray(reference, float)
        if not np.isfinite(intrinsic).all() or intrinsic.sum() <= 0:
            raise RuntimeError(f"intrinsic projection for {view} is empty or non-finite; "
                               "refusing to report a meaningless correlation")
        if not np.isfinite(reference).all() or reference.sum() <= 0:
            entry["status"] = "dr2 image empty or non-finite"
            result["views"][view] = entry
            continue
        # the delivered plane is the documented projection composed with the x-mirror; compare
        # both without preference, and record which was pre-declared
        mirrored = intrinsic[:, ::-1]
        entry.update({
            "shape_reference": list(reference.shape),
            "shape_intrinsic": list(intrinsic.shape),
            "corr_direct": pearson(reference, intrinsic),
            "corr_xmirror": pearson(reference, mirrored),
            "corr_xmirror_stored_100px_plane": pearson(
                reference.reshape(100, reference.shape[0] // 100, 100,
                                  reference.shape[0] // 100).mean(axis=(1, 3)),
                intrinsic_100[:, ::-1]),
            "pre_declared_relation": "xmirror",
            "intrinsic_azimuthal": azimuthal_power(intrinsic),
            "reference_azimuthal": azimuthal_power(reference),
            "intrinsic_signed_asymmetry": signed_asymmetry(intrinsic),
            "reference_signed_asymmetry": signed_asymmetry(reference),
            "intrinsic_central_fraction": float(
                intrinsic[intrinsic.shape[0] // 2 - 40:intrinsic.shape[0] // 2 + 40,
                          intrinsic.shape[1] // 2 - 40:intrinsic.shape[1] // 2 + 40].sum()
                / max(intrinsic.sum(), 1e-30)),
            "reference_central_fraction": float(
                reference[reference.shape[0] // 2 - 40:reference.shape[0] // 2 + 40,
                          reference.shape[1] // 2 - 40:reference.shape[1] // 2 + 40].sum()
                / max(reference.sum(), 1e-30)),
            "nodust_corr_direct": pearson(images.get("nodust"), intrinsic)
            if images.get("nodust") is not None else None,
        })
        result["views"][view] = entry
    atlas.unlink(missing_ok=True)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Spatial-domain and resolution audit")
    ap.add_argument("--stage", choices=("select", "raw", "all"), default="all")
    ap.add_argument("--out", type=Path, default=EVIDENCE)
    ap.add_argument("--work", type=Path, default=Path("/tmp/vdr_work"))
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N galaxies")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)

    evidence = cohort_evidence()
    reacquired = already_reacquired()
    retention = cohort_retention(evidence)

    selection_path = args.out / "sample_selection.json"
    if args.stage in ("select", "all"):
        selection = select(evidence, reacquired)
        selection["cohort_retention"] = retention
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
        print(json.dumps({"selection": selection["n_galaxies"],
                          "view_validation": len(selection["view_validation"]),
                          "percentiles": retention["out_of_domain_fraction_quantiles"]},
                         indent=1), flush=True)
    if args.stage == "select":
        return 0

    selection = json.loads(selection_path.read_text())
    targets = selection["resolution_sample"]
    if args.limit:
        targets = targets[:args.limit]
    depth = args.work / "per_galaxy"
    depth.mkdir(parents=True, exist_ok=True)

    view_ids = {row["galaxy_id"] for row in selection["view_validation"]}
    reference_ids = set(selection["reference_256"])
    logs = []
    for index, row in enumerate(targets, 1):
        sid = int(row["galaxy_id"])
        started = time.time()
        record = json.loads((COHORT / "galaxies" / f"{sid}.json").read_text())
        try:
            loaded = load_galaxy(sid, record, args.work)
            rel, mass = loaded["rel"], loaded["mass"]
            payload = {
                "subhalo_id": sid, "partition": row["partition"], "role": row.get("role"),
                "acquisition": loaded["meta"],
                "domain": domain_for(rel, mass),
                "resolution": resolution_for(rel, mass, sid in reference_ids),
                "silhouette": {
                    "n_particles": int(rel.shape[0]),
                    "total_mass_msun": float(mass.sum()),
                },
            }
            if sid in view_ids:
                payload["view_validation"] = view_validation_for(rel, mass, sid, args.work,
                                                                 record)
            (depth / f"galaxy_{sid}.json").write_text(json.dumps(payload, indent=1) + "\n")
            logs.append({"galaxy_id": sid, "ok": True,
                         "seconds": round(time.time() - started, 1)})
        except Exception as exc:  # noqa: BLE001
            text = str(exc)[:300]
            secret = __import__("os").environ.get("TNG_API_KEY", "")
            if secret and len(secret) > 6:
                text = text.replace(secret, "<redacted>")
            logs.append({"galaxy_id": sid, "ok": False, "error": f"{type(exc).__name__}: {text}"})
        print(json.dumps(logs[-1]), flush=True)
        (args.out / "run_log.json").write_text(json.dumps(logs, indent=1) + "\n")

    per_galaxy = [json.loads(p.read_text()) for p in sorted(depth.glob("galaxy_*.json"))]
    summary = aggregate(per_galaxy, retention, selection)
    (args.out / "domain_resolution_raw_summary.json").write_text(
        json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"galaxies": len(per_galaxy), "failures": sum(1 for l in logs if not l["ok"])},
                     indent=1))
    return 0 if all(l["ok"] for l in logs) else 1


def aggregate(rows: List[Dict], retention: Dict, selection: Dict) -> Dict[str, object]:
    if not rows:
        return {"schema": "galfold.view_domain_resolution.raw_summary/v1", "n_galaxies": 0,
                "cohort_retention": retention, "error": "no galaxy produced diagnostics",
                "sample_selection": {"n_galaxies": selection.get("n_galaxies"),
                                     "resolutions": selection.get("resolutions")}}
    cube = np.array([r["domain"]["cube"]["out_of_domain_mass_msun"]
                     / r["domain"]["cube"]["total_mass_msun"] for r in rows])
    sphere = np.array([r["domain"]["sphere"]["out_of_domain_mass_msun"]
                       / r["domain"]["sphere"]["total_mass_msun"] for r in rows])
    points = (0, 5, 25, 50, 75, 95, 100)
    view_validation = {}
    for row in rows:
        block = row.get("view_validation")
        if not block:
            continue
        view_validation[str(row["subhalo_id"])] = block["views"]

    def quantiles(values):
        return {f"p{p}": float(np.percentile(values, p)) for p in points}

    aperture_summary = {}
    for view in VIEWS:
        outside = [r["domain"]["aperture"][view]["aperture_correspondence"]
                   ["aperture_mass_from_outside_cube_fraction"] for r in rows]
        aperture_summary[view] = {
            "aperture_mass_from_outside_cube_fraction": quantiles(np.array(outside)),
            "cube_mass_outside_aperture_fraction": quantiles(np.array(
                [1.0 - r["domain"]["aperture"][view]
                 ["cube_mass_inside_aperture_projection_fraction"] for r in rows])),
        }
    resolution_rows = {}
    for row in rows:
        for n_vox, block in row["resolution"]["direct"].items():
            resolution_rows.setdefault(n_vox, []).append(block)
    resolution_summary = {}
    for n_vox, blocks in sorted(resolution_rows.items()):
        resolution_summary[n_vox] = {
            "n_galaxies": len(blocks),
            "empty_voxel_fraction": quantiles(np.array(
                [b["occupancy"]["empty_voxel_fraction"] for b in blocks])),
            "half_mass_radius_kpc": quantiles(np.array(
                [b["half_mass_radius_kpc"] for b in blocks])),
            "mass_conservation_max_relative_residual": float(max(
                abs(b["conservation"]["relative_conservation_residual"]) for b in blocks)),
            "q_b_over_a": quantiles(np.array([b["second_moments"]["q_b_over_a"] for b in blocks])),
            "particles_per_voxel": quantiles(np.array(
                [b["conservation"]["n_particles_in_domain"] for b in blocks])),
        }
    comparisons = {}
    for row in rows:
        for key, value in row["resolution"]["comparisons"].items():
            comparisons.setdefault(key, []).append(value)
    comparison_summary = {}
    for key, values in comparisons.items():
        comparison_summary[key] = {
            "n": len(values),
            "relative_l1_median": float(np.median([v["relative_l1"] for v in values])),
            "relative_l1_p95": float(np.percentile([v["relative_l1"] for v in values], 95)),
            "relative_l1_after_smoothing_median": float(np.median(
                [v.get("relative_l1_after_smoothing", np.nan) for v in values])),
            "peak_ratio_median": float(np.median([v["peak_ratio"] for v in values])),
            "mass_difference_max_msun": float(max(abs(v["mass_difference_msun"])
                                                  for v in values)),
        }
    return {
        "schema": "galfold.view_domain_resolution.raw_summary/v1",
        "n_galaxies": len(rows),
        "cohort_retention": retention,
        "sample_selection": {"n_galaxies": selection["n_galaxies"],
                             "resolutions": selection["resolutions"]},
        "cube_retention": {
            "out_of_domain_fraction_quantiles": quantiles(cube),
            "mean": float(cube.mean()),
        },
        "sphere_retention": {"out_of_domain_fraction_quantiles": quantiles(sphere)},
        "per_face_loss_fraction": {
            face: quantiles(np.array([r["domain"]["per_face_loss_fraction"][face]
                                      for r in rows]))
            for face in ("+x", "-x", "+y", "-y", "+z", "-z")},
        "particle_radius_kpc": {
            "max_of_max": float(max(r["domain"]["particle_radius_kpc"]["max"] for r in rows)),
            "p95_of_max": float(np.percentile(
                [r["domain"]["particle_radius_kpc"]["max"] for r in rows], 95)),
        },
        "half_mass_radius_3d_kpc": quantiles(np.array(
            [r["domain"]["half_mass_radius_3d_kpc"] for r in rows])),
        "half_mass_radius_over_40kpc": quantiles(np.array(
            [r["domain"]["half_mass_radius_3d_kpc"] / 40.0 for r in rows])),
        "aperture": aperture_summary,
        "aperture_volume_fraction": {view: SD.aperture_volume_fraction(view=view, n=48)
                                     for view in VIEWS},
        "resolution": resolution_summary,
        "comparisons": comparison_summary,
        "view_validation": view_validation,
        "centering_sources": {src: sum(1 for r in rows
                                       if r["acquisition"].get("centering_source") == src)
                              for src in {r["acquisition"].get("centering_source")
                                          for r in rows}},
        "per_galaxy": [{k: r[k] for k in ("subhalo_id", "partition", "silhouette")} |
                       {"cube_out_of_domain": r["domain"]["cube"]["out_of_domain_mass_msun"],
                        "half_mass_radius_kpc": r["domain"]["half_mass_radius_3d_kpc"],
                        "max_radius_kpc": r["domain"]["particle_radius_kpc"]["max"]}
                       for r in rows],
    }


if __name__ == "__main__":
    raise SystemExit(main())
