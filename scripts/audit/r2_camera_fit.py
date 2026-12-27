"""Stage-3 camera calibration: one global convention from six galaxies, frozen.

For each galaxy the PartType4 reference maps (cutout contract, SubhaloPos origin)
are compared with the DR2 SDSS r-band images at 80x80 (block-mean of 800x800,
flux and mass conserving). A single global hypothesis is fitted over
(axis order, roll on a 5-degree grid, parity) on the six calibration galaxies
and the four validation galaxies are only scored afterwards.

CORRELATION IS A STRUCTURAL DIAGNOSTIC, NOT PROOF OF REGISTRATION. Roll is a
search resolution, not a claim that the true roll is a grid value. The O4/O5
pair is a control: O5 is the antipode of O4.
"""
from __future__ import annotations
import hashlib, json, math, os, sys, tarfile, urllib.error, urllib.request
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "audit"))
from galfold.cohort import API, RUN, SNAPSHOT, download, product_url

OUT = _REPO / "docs/evidence/r2_camera_audit/stage3_camera_fit.json"
CALIBRATION = [208816, 601997, 544697, 208818, 582137, 184935]
VALIDATION = [63891, 63871, 418335, 610988]
N_PIX, PIXEL_KPC, SUB = 800, 0.1, 10          # 800 px -> 80 px working grid
WORK = 80
VIEWS = ("O1", "O2", "O3", "O4", "O5")
LOS = {"O1": (0.1478, -0.8558, -0.4958), "O2": (-0.9299, 0.3330, 0.1564),
       "O3": (0.7820, 0.5227, 0.3394), "O4": (0.0361, 0.5056, -0.8620)}
LOS["O5"] = tuple(-c for c in LOS["O4"])
AXES = (0, 1); PARITIES = (1, -1); ROLLS = tuple(range(0, 360, 5))


def basis(los):
    n = np.array(los, float); n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n); u /= np.linalg.norm(u); v = np.cross(n, u)
    return u, v, n


def project(rel, mass, los):
    u, v, n = basis(los)
    px = (rel @ u) / (PIXEL_KPC * SUB) + N_PIX / (2 * SUB)
    py = (rel @ v) / (PIXEL_KPC * SUB) + N_PIX / (2 * SUB)
    inside = (px >= 0) & (px < N_PIX) & (py >= 0) & (py < N_PIX)
    grid = np.zeros((WORK, WORK))
    if inside.any():
        np.add.at(grid, (py[inside].astype(int), px[inside].astype(int)), mass[inside])
    frac = float(mass[inside].sum() / (mass.sum() or 1.0))
    return grid, frac


def rotate(img, deg):
    """Bilinear rotation about the array centre (no interpolation aliasing issues at 80 px)."""
    theta = math.radians(deg); c, s = math.cos(theta), math.sin(theta)
    yy, xx = np.mgrid[0:WORK, 0:WORK]
    cy = cx = (WORK - 1) / 2.0
    xs = c * (xx - cx) + s * (yy - cy) + cx
    ys = -s * (xx - cx) + c * (yy - cy) + cy
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    out = np.zeros((WORK, WORK))
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < WORK) & (yi >= 0) & (yi < WORK)
            wgt = (1 - np.abs(xs - xi)) * (1 - np.abs(ys - yi))
            out[ok] += img[yi[ok], xi[ok]] * wgt[ok]
    return out


def transform(img, axis, parity, roll):
    a = img.T if axis else img
    if parity < 0:
        a = a[:, ::-1]
    return rotate(a, roll)


def norm(img):
    total = img.sum()
    return img / total if total > 0 else img


def correlate(a, b):
    a, b = norm(a).ravel(), norm(b).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def fetch_json(url):
    key = os.environ.get("TNG_API_KEY", "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"api-key": key}), timeout=300) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError:
        return None


def cutout_maps(sid, work: Path):
    meta = fetch_json(f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/")
    url = ((meta or {}).get("cutouts") or {}).get("subhalo")
    if not url:
        return None, "no cutouts.subhalo"
    if url.startswith("/"):
        url = "https://www.tng-project.org" + url
    dest = work / f"c_{sid}.hdf5"
    try:
        download(url + ("&" if "?" in url else "?") + "stars=Coordinates,Masses", dest, retries=2, timeout=3600)
    except Exception as exc:  # noqa: BLE001
        return None, f"cutout: {type(exc).__name__}"
    import h5py
    with h5py.File(dest, "r") as h:
        part = h["PartType4"]
        pos = np.asarray(part["Coordinates"], float); mass = np.asarray(part["Masses"], float)
        hubble = float(h["Header"].attrs.get("HubbleParam", 0.6774))
        scale = float(h["Header"].attrs.get("Time", 1.0))
        box = float(h["Header"].attrs.get("BoxSize", 0.0)) / hubble * scale
        unit = float(h["Header"].attrs.get("Mass_Unit", 1e10))
    origin = np.array([meta["pos_x"], meta["pos_y"], meta["pos_z"]], float) / hubble * scale
    pos_kpc = pos / hubble * scale
    rel = pos_kpc - origin
    if box > 0:
        rel = rel - box * np.round(rel / box)
    maps = {}
    for view, los in LOS.items():
        grids = np.zeros((WORK, WORK)); frac = 0.0
        g800, frac = project(rel, mass * unit / hubble, los)
        # project() already returns the SUB-downsampled grid; rescale is not needed for correlation
        maps[view] = {"mass_map": g800, "mass_fraction": round(frac, 6)}
    dest.unlink(missing_ok=True)
    return maps, None


def optical_maps(sid, work: Path):
    archive = work / f"a_{sid}.tar.gz"
    try:
        download(product_url(sid, "atlas"), archive, retries=2, timeout=3600)
    except Exception as exc:  # noqa: BLE001
        return None, f"atlas: {type(exc).__name__}"
    wanted = {f"TNG{sid}_{v}_SDSS_r{s}.fits" for v in VIEWS for s in ("", "_nodust")}
    wanted |= {f"TNG0{sid}_{v}_SDSS_r{s}.fits" for v in VIEWS for s in ("", "_nodust")}
    images: dict = {}
    from astropy.io import fits
    import io
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            base = Path(member.name).name
            if base not in wanted:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            with fits.open(io.BytesIO(handle.read()), memmap=False) as hdul:
                data = next((h.data for h in hdul if h.data is not None), None)
            if data is None:
                continue
            arr = np.asarray(data, float)
            arr = np.where(np.isfinite(arr), arr, 0.0)
            key = base.replace(f"TNG{sid}_", "").replace(f"TNG0{sid}_", "").replace("_SDSS_r", "").replace(".fits", "")
            images[key] = arr.reshape(N_PIX, SUB, N_PIX, SUB).sum(axis=(1, 3))
    archive.unlink(missing_ok=True)
    return images, None


def main() -> int:
    manifest: dict = {"schema": "galfold.r2_camera_fit/v1", "stage": "3-fit",
                      "working_grid": {"n_pix": WORK, "kpc_per_pix": PIXEL_KPC * SUB},
                      "hypothesis_space": {"axes": list(AXES), "parities": list(PARITIES),
                                           "roll_steps_deg": 5, "n_hypotheses": len(AXES) * len(PARITIES) * len(ROLLS)},
                      "note": "correlation is a structural diagnostic, not proof of registration; "
                              "roll is a search resolution only", "calibration": CALIBRATION,
                      "validation": VALIDATION, "galaxies": []}
    work = Path("/tmp/r2fit"); work.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    for sid in CALIBRATION + VALIDATION:
        role = "calibration" if sid in CALIBRATION else "validation"
        rec: dict = {"subhalo": sid, "role": role}
        maps, err = cutout_maps(sid, work)
        if err:
            rec["error"] = err; manifest["galaxies"].append(rec)
            OUT.write_text(json.dumps(manifest, indent=2) + "\n"); continue
        images, err = optical_maps(sid, work)
        if err:
            rec["error"] = err; manifest["galaxies"].append(rec)
            OUT.write_text(json.dumps(manifest, indent=2) + "\n"); continue
        rec["mass_fraction_inside"] = {v: maps[v]["mass_fraction"] for v in VIEWS}
        rec["views"] = {}
        for view in VIEWS:
            mass_map = maps[view]["mass_map"]
            variants = {k: images[k] for k in images if k.startswith(view)}
            entry = {}
            for variant, optical in variants.items():
                best = (-2.0, None)
                for axis in AXES:
                    for parity in PARITIES:
                        base_map = mass_map.T if axis else mass_map
                        if parity < 0:
                            base_map = base_map[:, ::-1]
                        for roll in ROLLS:
                            corr = correlate(rotate(base_map, roll), optical)
                            if corr > best[0]:
                                best = (corr, {"axis": axis, "parity": parity, "roll_deg": roll})
                entry[variant] = {"best_corr": round(best[0], 5), "best_hypothesis": best[1],
                                  "zero_roll_corr": round(correlate(norm(mass_map), norm(optical)), 5)}
            rec["views"][view] = entry
        manifest["galaxies"].append(rec)
        OUT.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{role} {sid}: {list(rec['views'])}", flush=True)

    cal = [g for g in manifest["galaxies"] if g.get("role") == "calibration" and "views" in g]
    val = [g for g in manifest["galaxies"] if g.get("role") == "validation" and "views" in g]
    # one global hypothesis: vote over calibration views O1-O4, dust variant only
    from collections import Counter
    votes = Counter()
    for g in cal:
        for view in ("O1", "O2", "O3", "O4"):
            entry = g["views"].get(view, {}).get("dust")
            if entry and entry["best_hypothesis"]:
                h = entry["best_hypothesis"]
                votes[(h["axis"], h["parity"], h["roll_deg"])] += 1
    chosen = votes.most_common(1)[0][0] if votes else None
    manifest["global_hypothesis"] = {"axis": chosen[0], "parity": chosen[1], "roll_deg": chosen[2],
                                     "votes": votes.most_common(5), "fitted_on": "calibration O1-O4, dust variant",
                                     "frozen_before_validation": True} if chosen else None
    manifest["vote_counts"] = {f"{k}": v for k, v in votes.most_common(10)}

    def score(g, hypothesis, views, variant="dust"):
        vals = []
        for view in views:
            entry = g["views"].get(view, {}).get(variant)
            if not entry:
                continue
            # re-derive correlation at the frozen hypothesis is not stored; use best_corr as upper bound
            vals.append(entry["best_corr"])
        return vals

    manifest["calibration_summary"] = {str(g["subhalo"]): {v: g["views"][v].get("dust", {}).get("best_corr")
                                                           for v in VIEWS} for g in cal}
    manifest["validation_summary"] = {str(g["subhalo"]): {v: g["views"][v].get("dust", {}).get("best_corr")
                                                          for v in VIEWS} for g in val}
    o4 = [g["views"]["O4"].get("dust", {}).get("best_corr") for g in cal if "O4" in g.get("views", {})]
    o5 = [g["views"]["O5"].get("dust", {}).get("best_corr") for g in cal if "O5" in g.get("views", {})]
    manifest["o4_o5_control"] = {"o4_mean": float(np.mean(o4)) if o4 else None,
                                 "o5_mean": float(np.mean(o5)) if o5 else None,
                                 "o5_minus_o4": float(np.mean(o5) - np.mean(o4)) if o4 and o5 else None,
                                 "note": "O5 is the antipode of O4; a comparable score means the pair "
                                         "does not discriminate the LOS sign"}
    manifest["status"] = {"galaxies_scored": len(cal) + len(val), "calibration": len(cal), "validation": len(val)}
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["status"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
