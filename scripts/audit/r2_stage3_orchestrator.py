"""Stage 3 orchestrator: PartType4 semantics -> stellar-only maps -> camera fit.

Order of operations, each an independently persisted artifact:

1. For every frozen galaxy, fetch the subhalo cutout with
   stars=Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs, split it into
   genuine stars (formation time > 0) and wind-phase particles (<= 0), and
   reconcile both against the catalogue (mass_stars, windmass, len_stars).
2. Project ONLY genuine stars into 800x800 maps of 100 pc pixels over 80 kpc for
   O1-O5, with CIC mass assignment, SubhaloPos origin and periodic wrapping.
3. Fit one global camera hypothesis (axis order, parity, 5-degree roll grid) on
   the six calibration galaxies, freeze it, then score the four validation
   galaxies. Report the O4/O5 antipodal relation as a geometric prediction.

Correlation is a structural diagnostic, never proof of registration, and mass
conservation is projection accounting, never proof of geometry.
"""
from __future__ import annotations
import json, math, os, sys, tarfile, time, traceback, urllib.error, urllib.parse, urllib.request
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import API, RUN, SNAPSHOT, product_url

EV = _REPO / "docs/evidence/r2_camera_audit"
RECON, STARMAP, FIT = (EV / "stage3_mass_reconciliation.json",
                       EV / "stage3_star_only_reference_manifest.json",
                       EV / "stage3_camera_fit_results.json")
CALIBRATION = [208816, 601997, 544697, 208818, 582137, 184935]
VALIDATION = [63891, 63871, 418335, 610988]
N_PIX, PIXEL_KPC, SUB, WORK = 800, 0.1, 10, 80
FIELDS = "Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs"
VIEWS = ("O1", "O2", "O3", "O4", "O5")
LOS = {"O1": (0.1478, -0.8558, -0.4958), "O2": (-0.9299, 0.3330, 0.1564),
       "O3": (0.7820, 0.5227, 0.3394), "O4": (0.0361, 0.5056, -0.8620)}
LOS["O5"] = tuple(-c for c in LOS["O4"])
AXES, PARITIES, ROLLS = (0, 1), (1, -1), tuple(range(0, 360, 5))
N_HYP = len(AXES) * len(PARITIES) * len(ROLLS)


# ---------------------------------------------------------------- utilities
def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def sanitise(text: str) -> str:
    secret = os.environ.get("TNG_API_KEY", "")
    if secret and len(secret) > 6:
        text = text.replace(secret, "<redacted>")
    return text[:3000]


def fetch_json(url: str):
    key = os.environ.get("TNG_API_KEY", "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"api-key": key}), timeout=300) as r:
            return json.loads(r.read().decode()), r.status, ""
    except urllib.error.HTTPError as exc:
        return None, exc.code, sanitise(exc.read(500).decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        return None, 0, sanitise(f"{type(exc).__name__}: {exc}")


def fetch_cutout(url: str, dest: Path) -> dict:
    key = os.environ.get("TNG_API_KEY", "")
    sep = "&" if "?" in url else "?"
    full = f"{url}{sep}{urllib.parse.urlencode({'stars': FIELDS})}"
    started = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(full, headers={"api-key": key}), timeout=3600) as r:
            with dest.open("wb") as fh:
                total = 0
                for block in iter(lambda: r.read(1 << 22), b""):
                    fh.write(block); total += len(block)
            return {"status": r.status, "bytes": total,
                    "content_type": r.headers.get("Content-Type", ""),
                    "duration_s": round(time.time() - started, 1),
                    "fields": FIELDS, "url_path": url.split("?")[0].replace("https://www.tng-project.org", "")}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error_body": sanitise(exc.read(900).decode("utf-8", "replace")),
                "duration_s": round(time.time() - started, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"status": None, "error": sanitise(f"{type(exc).__name__}: {exc}")}


def universe(attrs: dict) -> dict:
    hubble = float(attrs.get("HubbleParam", 0.6774))
    scale = float(attrs.get("Time", 1.0 / (1.0 + float(attrs.get("Redshift", 0.0)))))
    return {"hubble": hubble, "scale_factor": scale,
            "box_ckpch": float(attrs.get("BoxSize", 0.0)),
            "box_kpc": float(attrs.get("BoxSize", 0.0)) / hubble * scale,
            "mass_unit_msun": float(attrs.get("Mass_Unit", 1e10)),
            "coord_conversion": "ckpc/h comoving -> physical kpc via a/h",
            "mass_conversion": "1e10 Msun/h -> physical Msun via 1e10/h",
            "redshift": float(attrs.get("Redshift", 0.0))}


def basis(los):
    n = np.array(los, float); n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n); u /= np.linalg.norm(u); v = np.cross(n, u)
    return u, v, n


def project_cic(rel_kpc, mass, los, npix=N_PIX, pixel=PIXEL_KPC):
    """CIC mass assignment of genuine stellar mass onto the image plane."""
    u, v, n = basis(los)
    fx = (rel_kpc @ u) / pixel + npix / 2.0 - 0.5
    fy = (rel_kpc @ v) / pixel + npix / 2.0 - 0.5
    inside = (fx >= -0.5) & (fx < npix - 0.5) & (fy >= -0.5) & (fy < npix - 0.5)
    mass = mass[inside]; fx = fx[inside]; fy = fy[inside]
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    dx, dy = fx - x0, fy - y0
    grid = np.zeros((npix, npix))
    for ox, oy, w in ((0, 0, (1 - dx) * (1 - dy)), (1, 0, dx * (1 - dy)),
                      (0, 1, (1 - dx) * dy), (1, 1, dx * dy)):
        xi, yi = x0 + ox, y0 + oy
        ok = (xi >= 0) & (xi < npix) & (yi >= 0) & (yi < npix)
        np.add.at(grid, (yi[ok], xi[ok]), (mass * w)[ok])
    return {"grid": grid, "mass_inside": float(mass.sum()), "n_inside": int(inside.sum()),
            "u": u, "v": v, "los": n}


def downsample(grid: np.ndarray, factor: int = SUB) -> np.ndarray:
    a = grid.reshape(WORK, factor, WORK, factor)
    return a.sum(axis=(1, 3))


def rotate(img, deg):
    theta = math.radians(deg); c, s = math.cos(theta), math.sin(theta)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    cy = cx = (img.shape[0] - 1) / 2.0
    xs = c * (xx - cx) + s * (yy - cy) + cx
    ys = -s * (xx - cx) + c * (yy - cy) + cy
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    out = np.zeros_like(img, dtype=float)
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < img.shape[1]) & (yi >= 0) & (yi < img.shape[0])
            w = (1 - np.abs(xs - xi)) * (1 - np.abs(ys - yi))
            out[ok] += img[yi[ok], xi[ok]] * w[ok]
    return out


def apply_hypothesis(mass_map, axis, parity, roll):
    a = mass_map.T if axis else mass_map
    if parity < 0:
        a = a[:, ::-1]
    return rotate(a, roll) if roll else a


def norm(img):
    total = float(img.sum())
    return img / total if total > 0 else img


def correlate(a, b):
    a, b = norm(a).ravel(), norm(b).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- per galaxy
def process(sid: int, role: str, work: Path) -> dict:
    rec = {"subhalo": sid, "role": role, "stage": "start"}
    t0 = time.time()
    meta, status, err = fetch_json(f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/")
    rec["catalogue_status"] = status
    if meta is None:
        rec.update(error=f"catalogue HTTP {status}", detail=err); return rec
    rec["stage"] = "catalogue_ok"
    cut_url = ((meta.get("cutouts") or {}).get("subhalo")
               or f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/cutout.hdf5")
    if cut_url.startswith("/"):
        cut_url = "https://www.tng-project.org" + cut_url
    dest = work / f"c_{sid}.hdf5"
    rec["cutout"] = fetch_cutout(cut_url, dest)
    if rec["cutout"].get("status") != 200 or not dest.exists():
        rec.update(error=f"cutout HTTP {rec['cutout'].get('status')}"); return rec
    rec["stage"] = "cutout_ok"

    import h5py
    with h5py.File(dest, "r") as h:
        if "PartType4" not in h:
            rec.update(error=f"no PartType4; top={list(h)}"); return rec
        p = h["PartType4"]
        rec["hdf5_part4_keys"] = sorted(p)
        need = ("Coordinates", "Masses", "GFM_StellarFormationTime", "ParticleIDs")
        if any(k not in p for k in need):
            rec.update(error=f"missing fields {[k for k in need if k not in p]}"); return rec
        pos = np.asarray(p["Coordinates"], float)
        mass = np.asarray(p["Masses"], float)
        ftime = np.asarray(p["GFM_StellarFormationTime"], float)
        pids = np.asarray(p["ParticleIDs"], np.int64)
        attrs = {}
        for key in ("HubbleParam", "Time", "BoxSize", "Mass_Unit", "Redshift", "Omega0", "OmegaLambda"):
            for scope in (h["Header"] if "Header" in h else h,):
                if key in scope.attrs:
                    attrs[key] = float(scope.attrs[key])
    u = universe(attrs)
    rec["units"] = u
    origin = np.array([meta["pos_x"], meta["pos_y"], meta["pos_z"]], float)
    rec["origin"] = {"kind": "SubhaloPos", "ckpch": origin.tolist(),
                     "source_fields": ["pos_x", "pos_y", "pos_z"]}

    finite = np.isfinite(pos).all() and np.isfinite(mass).all() and np.isfinite(ftime).all()
    if pos.ndim != 2 or pos.shape[1] != 3 or mass.shape != (pos.shape[0],):
        rec.update(error=f"bad shapes pos={pos.shape} mass={mass.shape}"); return rec
    rec["checks"] = {"finite_arrays": bool(finite), "counts_equal": bool(
        pos.shape[0] == mass.shape[0] == ftime.shape[0] == pids.shape[0]),
        "unique_particle_ids": bool(np.unique(pids).size == pids.size),
        "mass_positive": bool((mass > 0).all())}
    if not all(rec["checks"].values()):
        rec["error"] = "array integrity checks failed"; return rec

    scale, hubble, munit = u["scale_factor"], u["hubble"], u["mass_unit_msun"]
    mass_msun = mass * munit / hubble
    star = ftime > 0
    wind = ~star
    M_all, M_star, M_wind = float(mass_msun.sum()), float(mass_msun[star].sum()), float(mass_msun[wind].sum())
    cat_star = float(meta.get("mass_stars", "nan")) * 1e10 / hubble
    cat_wind = float(meta.get("windmass", "nan")) * 1e10 / hubble
    cat_len = meta.get("len_stars")
    rec["populations"] = {
        "A_all": {"n": int(pos.shape[0]), "mass_msun": M_all},
        "B_stars": {"n": int(star.sum()), "mass_msun": M_star},
        "C_wind": {"n": int(wind.sum()), "mass_msun": M_wind},
        "decomposition_residual_msun": abs(M_all - (M_star + M_wind)),
        "wind_mass_fraction": round(M_wind / M_all, 6) if M_all else None}
    rec["catalogue"] = {"mass_stars_msun": cat_star, "windmass_msun": cat_wind,
                        "len_stars": cat_len, "len": meta.get("len"), "mass_gas": meta.get("mass_gas"),
                        "raw_keys": {k: meta.get(k) for k in ("mass_stars", "windmass", "len_stars", "len", "mass_gas")}}
    rec["reconciliation"] = {
        "raw_over_catalogue": round(M_all / cat_star, 4) if cat_star else None,
        "stellar_over_catalogue": round(M_star / cat_star, 4) if cat_star else None,
        "wind_over_catalogue_wind": round(M_wind / cat_wind, 4) if cat_wind else None,
        "stellar_residual_msun": M_star - cat_star if cat_star == cat_star else None,
        "stellar_relative_residual": round((M_star - cat_star) / cat_star, 5) if cat_star else None,
        "count_stars_over_len_stars": round(int(star.sum()) / cat_len, 4) if cat_len else None,
        "wind_explains_discrepancy": bool(cat_star and abs(M_star - cat_star) / cat_star < abs(M_all - cat_star) / cat_star)}
    rec["formation_time_stats"] = {"min": float(ftime.min()), "max": float(ftime.max()),
                                   "n_zero": int((ftime == 0).sum()), "n_negative": int((ftime < 0).sum())}
    rec["stage"] = "semantics_ok"

    rel = pos / hubble * scale - origin / hubble * scale
    if u["box_kpc"] > 0:
        rel = rel - u["box_kpc"] * np.round(rel / u["box_kpc"])
    star_mass = mass_msun[star]
    star_rel = rel[star]
    total_star = float(star_mass.sum())

    maps80, meta_views = {}, {}
    for view in VIEWS:
        out = project_cic(star_rel, star_mass, LOS[view])
        down = downsample(out["grid"])
        cons = abs(out["grid"].sum() - out["mass_inside"]) / (out["mass_inside"] or 1.0)
        maps80[view] = down
        uu, vv, nn = basis(LOS[view])
        meta_views[view] = {
            "n_stars_inside": out["n_inside"], "stellar_mass_inside_msun": out["mass_inside"],
            "stellar_mass_outside_msun": round(total_star - out["mass_inside"], 6),
            "mass_fraction_inside": round(out["mass_inside"] / (total_star or 1.0), 6),
            "conservation_residual": cons,
            "assignment": "CIC",
            "pixel_mass_units": "Msun/pixel", "surface_density_units": "Msun/kpc^2",
            "pixel_scale_kpc": PIXEL_KPC, "fov_kpc": N_PIX * PIXEL_KPC,
            "projection_matrix": np.round(np.vstack([uu, vv, nn]), 8).tolist(),
            "determinant": round(float(np.linalg.det(np.vstack([uu, vv, nn]))), 8),
            "los_unit": [round(float(c), 6) for c in LOS[view]],
            "map_sha256_80": __import__("hashlib").sha256(np.round(down, 6).tobytes()).hexdigest()}
    rec["views"] = meta_views
    # antipodal geometric prediction: with a fixed reference axis, basis(O5) mirrors x of basis(O4)
    B4 = np.vstack(basis(LOS["O4"])); B5 = np.vstack(basis(LOS["O5"]))
    rec["antipodal"] = {"basis_relation": np.round(B5 @ B4.T, 8).tolist(),
                        "corr_direct": round(correlate(maps80["O4"], maps80["O5"]), 6),
                        "corr_mirror_x": round(correlate(maps80["O4"], maps80["O5"][:, ::-1]), 6),
                        "expected_pixel_relation": "x5 = -x4, y5 = y4 (mirror in x) for a fixed reference axis"}
    rec["stage"] = "projected"
    dest.unlink(missing_ok=True)
    rec["mass_maps80"] = maps80
    rec["duration_s"] = round(time.time() - t0, 1)
    return rec


def optical_maps(sid: int, work: Path) -> dict:
    from astropy.io import fits
    import io
    arc = work / f"a_{sid}.tar.gz"
    t0 = time.time()
    from galfold.cohort import download
    download(product_url(sid, "atlas"), arc, retries=2, timeout=3600)
    targets = {}
    for view in VIEWS:
        for variant in ("r", "r_nodust", "i_nodust"):
            targets[f"TNG{sid}_{view}_SDSS_{variant}.fits"] = (view, "dust" if variant == "r" else variant)
            targets[f"TNG0{sid}_{view}_SDSS_{variant}.fits"] = (view, "dust" if variant == "r" else variant)
    out = {}
    with tarfile.open(arc, "r:gz") as tar:
        for member in tar.getmembers():
            base = Path(member.name).name
            if base not in targets:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            with fits.open(io.BytesIO(fh.read()), memmap=False) as hdul:
                data = next((h.data for h in hdul if h.data is not None), None)
            if data is None:
                continue
            arr = np.asarray(data, float)
            arr = np.where(np.isfinite(arr), arr, 0.0)
            view, variant = targets[base]
            out[(view, variant)] = downsample(arr)
    arc.unlink(missing_ok=True)
    return {"maps": out, "seconds": round(time.time() - t0, 1),
            "files": sorted({f"{v}:{k}" for v, k in [tuple(x) for x in out]})}


def main() -> int:
    work = Path("/tmp/r2s3x"); work.mkdir(parents=True, exist_ok=True)
    recon = {"schema": "galfold.stage3_mass_reconciliation/v1",
             "cutout_fields": FIELDS, "units_note": "catalogue and particle masses in 1e10 Msun/h -> /h",
             "catalogue_fields_used": ["mass_stars", "windmass", "len_stars", "mass_gas"],
             "galaxies": []}
    star_manifest = {"schema": "galfold.stage3_star_only_reference/v1",
                     "population": "B_stars (GFM_StellarFormationTime > 0)",
                     "grid": {"n_pix": N_PIX, "pixel_kpc": PIXEL_KPC, "fov_kpc": N_PIX * PIXEL_KPC},
                     "assignment": "CIC", "origin": "SubhaloPos with periodic wrap",
                     "conservation_note": "projection accounting identity, not proof of geometry",
                     "galaxies": []}
    fit = {"schema": "galfold.stage3_camera_fit/v2", "hypothesis_space":
           {"axes": list(AXES), "parities": list(PARITIES), "roll_steps_deg": 5, "n_hypotheses": N_HYP},
           "selection_metric": "mean Pearson correlation on calibration O1-O4, r_nodust",
           "diagnostics": ["dust r", "i_nodust", "O5 antipodal"], "galaxies": {}}
    atomic_write(RECON, recon); atomic_write(STARMAP, star_manifest); atomic_write(FIT, fit)

    data = {}
    for sid in CALIBRATION + VALIDATION:
        role = "calibration" if sid in CALIBRATION else "validation"
        entry = {"subhalo": sid, "role": role, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        t0 = time.time()
        try:
            rec = process(sid, role, work)
            maps = rec.pop("mass_maps80", None)
            entry.update(rec)
            if maps is not None:
                opt = optical_maps(sid, work)
                entry["optical"] = {"seconds": opt["seconds"], "images": opt["files"]}
                data[sid] = {"role": role, "mass": maps, "optical": opt["maps"]}
            entry["ok"] = "views" in rec and maps is not None
        except Exception as exc:  # noqa: BLE001 - one galaxy must never kill the run
            entry.update(ok=False, exception_class=type(exc).__name__,
                         exception_message=sanitise(str(exc)),
                         traceback=sanitise(traceback.format_exc()))
        entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry["duration_s"] = round(time.time() - t0, 1)
        recon["galaxies"].append({k: v for k, v in entry.items() if k in
                                  ("subhalo", "role", "populations", "catalogue", "reconciliation",
                                   "formation_time_stats", "units", "checks", "error", "ok",
                                   "traceback", "exception_class", "duration_s")})
        star_manifest["galaxies"].append({k: v for k, v in entry.items() if k in
                                          ("subhalo", "role", "views", "antipodal", "origin", "units", "ok")})
        fit["galaxies"][str(sid)] = {"role": role, "ok": entry.get("ok"),
                                     "exception_class": entry.get("exception_class"),
                                     "traceback": entry.get("traceback")}
        atomic_write(RECON, recon); atomic_write(STARMAP, star_manifest); atomic_write(FIT, fit)
        print(f"{role} {sid}: ok={entry.get('ok')} err={str(entry.get('error'))[:60]}", flush=True)

    # ---------------- global calibration on the six calibration galaxies
    cal = {s: d for s, d in data.items() if d["role"] == "calibration"}
    val = {s: d for s, d in data.items() if d["role"] == "validation"}
    scores = {}
    for axis in AXES:
        for parity in PARITIES:
            for roll in ROLLS:
                vals = []
                for sid, d in cal.items():
                    for view in ("O1", "O2", "O3", "O4"):
                        opt = d["optical"].get((view, "r_nodust"))
                        if opt is None:
                            continue
                        vals.append(correlate(apply_hypothesis(d["mass"][view], axis, parity, roll), opt))
                if vals:
                    scores[(axis, parity, roll)] = float(np.mean(vals))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best = ranked[0][0] if ranked else None
    fit["hypotheses_evaluated"] = len(scores)
    fit["top5"] = [{"axis": k[0], "parity": k[1], "roll_deg": k[2], "mean_corr": round(v, 6)}
                   for k, v in ranked[:5]]
    fit["best"] = {"axis": best[0], "parity": best[1], "roll_deg": best[2],
                   "score": round(ranked[0][1], 6), "fitted_on": "calibration O1-O4 only",
                   "frozen_before_validation": True} if best else None
    fit["margin_to_second"] = round(ranked[0][1] - ranked[1][1], 6) if len(ranked) > 1 else None

    def score_subset(subset, views=("O1", "O2", "O3", "O4"), variant="r_nodust"):
        per = {}
        for sid, d in subset.items():
            corrs = []
            for view in views:
                opt = d["optical"].get((view, variant))
                if opt is None:
                    continue
                corrs.append(correlate(apply_hypothesis(d["mass"][view], best[0], best[1], best[2]), opt))
            per[str(sid)] = {"mean": round(float(np.mean(corrs)), 6) if corrs else None,
                             "per_view": {v: round(c, 5) for v, c in zip(views, corrs)}}
        agg = [v["mean"] for v in per.values() if v["mean"] is not None]
        return per, (round(float(np.mean(agg)), 6) if agg else None)

    if best:
        cp, ca = score_subset(cal)
        vp, va = score_subset(val)
        fit["calibration_results"] = {"per_galaxy": cp, "aggregate_mean": ca}
        fit["validation_results"] = {"per_galaxy": vp, "aggregate_mean": va,
                                     "transfer_gap": round(ca - va, 6) if (ca is not None and va is not None) else None}
        fit["diagnostics"] = {
            "calibration_dust_r": score_subset(cal, variant="dust")[1],
            "calibration_i_nodust": score_subset(cal, variant="i_nodust")[1],
            "validation_dust_r": score_subset(val, variant="dust")[1],
            "validation_i_nodust": score_subset(val, variant="i_nodust")[1]}
        # leave-one-calibration-galaxy-out robustness
        loo = {}
        for drop in cal:
            subset = {s: d for s, d in cal.items() if s != drop}
            vals = []
            for sid, d in subset.items():
                for view in ("O1", "O2", "O3", "O4"):
                    opt = d["optical"].get((view, "r_nodust"))
                    if opt is not None:
                        vals.append(correlate(apply_hypothesis(d["mass"][view], best[0], best[1], best[2]), opt))
            loo[str(drop)] = round(float(np.mean(vals)), 6) if vals else None
        fit["leave_one_out"] = loo
        # oracle upper bound per validation galaxy (diagnostic only)
        oracle = {}
        for sid, d in val.items():
            bestc = -2.0
            for view in ("O1", "O2", "O3", "O4"):
                opt = d["optical"].get((view, "r_nodust"))
                if opt is None:
                    continue
                for axis in AXES:
                    for parity in PARITIES:
                        for roll in ROLLS:
                            bestc = max(bestc, correlate(apply_hypothesis(d["mass"][view], axis, parity, roll), opt))
            oracle[str(sid)] = round(bestc, 6)
        fit["validation_oracle_upper_bound"] = {"per_galaxy": oracle,
                                                "note": "diagnostic only; never used for fitting"}
        o4 = [d["optical"].get(("O4", "r_nodust")) for d in list(cal.values()) + list(val.values())]
        fit["o4_o5_geometric_control"] = {
            "expected": "x5 = -x4, y5 = y4 (mirror in x) for a fixed reference axis",
            "per_galaxy": {str(s): {"corr_direct": None, "corr_mirror_x": (lambda m: m)(0)} for s in []},
        }
        antipodal = {}
        for sid, d in {**cal, **val}.items():
            m4, m5 = d["mass"]["O4"], d["mass"]["O5"]
            antipodal[str(sid)] = {"corr_direct": round(correlate(m4, m5), 6),
                                   "corr_mirror_x": round(correlate(m4, m5[:, ::-1]), 6),
                                   "corr_mirror_y": round(correlate(m4, m5[::-1, :]), 6)}
        fit["o4_o5_geometric_control"]["per_galaxy"] = antipodal
        mirror = [v["corr_mirror_x"] for v in antipodal.values()]
        fit["o4_o5_geometric_control"]["mean_mirror_x_corr"] = round(float(np.mean(mirror)), 6) if mirror else None
        fit["o4_o5_geometric_control"]["los_sign_status"] = "unresolved: mass projection is symmetric under LOS reversal"
    fit["status"] = {"galaxies_processed": len(recon["galaxies"]),
                     "galaxies_ok": sum(1 for g in recon["galaxies"] if g.get("ok")),
                     "hypotheses_evaluated": len(scores)}
    atomic_write(FIT, fit)
    print(json.dumps(fit["status"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
