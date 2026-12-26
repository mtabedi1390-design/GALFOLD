"""Stage 3B: PartType4 vs published DR2 stellar-mass maps, transform identifiability.

Reuses the Stage-3 projection code (single implementation) for the particle side and
compares it against the archive's ``stellarmass.fits`` product, which is an independent
physical map produced by the SKIRT pipeline rather than by us.

Missions: product availability and contract, physical cross-validation, effective-transform
canonicalisation, strengthened scoring with radial baselines and controls, O4/O5 check on
published maps, and centring offsets.
"""
from __future__ import annotations
import hashlib, io, json, math, os, re, sys, tarfile, time, traceback
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "audit"))
from galfold.cohort import product_url
import r2_stage3_orchestrator as O

EV = _REPO / "docs/evidence/r2_camera_audit"
AVAIL = EV / "stage3b_physical_map_availability.json"
VALID = EV / "stage3b_physical_map_validation.json"
COMPARE = EV / "stage3b_parttype4_vs_sigmastar.json"
EQUIV = EV / "stage3b_effective_transform_equivalence.json"
PHYS = ("stellarmass", "dustmass", "sfr", "stellarmetallicity", "gasmass", "gasmetallicity", "stellarage")
BANDS = ("g_nodust", "r_nodust", "i_nodust", "g_attenuated", "r_attenuated", "i_attenuated")
SDSS_BANDS = ("u", "g", "r", "i", "z")
INSTRUMENTS = ("SDSS", "UKIDSS", "WISE", "GALEX", "PACS", "SPIRE", "SCUBA2")
PHYSICAL = ("stellarmass", "dustmass", "sfr", "stellarmetallicity", "gasmass",
            "gasmetallicity", "stellarage")
_MEMBER_RE = re.compile(
    r"^TNG0*(?P<sid>\d+)_(?P<view>O[1-5]|FO|EO)_"
    r"(?P<product>(?P<instr>" + "|".join(INSTRUMENTS) + r")_(?P<band>[A-Za-z0-9]+)|"
    + "|".join(PHYSICAL) + r")(?P<nodust>_nodust)?\.fits$")


def classify_member(name: str):
    """Parse an archive member. Returns None for anything unrecognised.

    kind: "optical" (instrument intensity) or "physical" (surface-density style map).
    Never guesses: an unparsed name is excluded, not defaulted.
    """
    base = Path(name).name
    m = _MEMBER_RE.match(base)
    if not m:
        return None
    product = m.group("product")
    instr = m.group("instr")
    kind = "optical" if instr else "physical"
    return {"member": base, "subhalo": int(m.group("sid")), "view": m.group("view"),
            "kind": kind, "instrument": instr,
            "quantity": (m.group("band") if instr else product),
            "band": (m.group("band") if instr else None),
            "variant": "nodust" if m.group("nodust") else "attenuated"}

WORK = O.WORK


def effective_matrix(axis: int, parity: int, roll_deg: float) -> np.ndarray:
    """2x2 matrix of the combined image-plane operation (transpose, flip, rotate)."""
    t = math.radians(roll_deg)
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    F = np.array([[-1.0, 0.0], [0.0, 1.0]])
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    return R @ (F if parity < 0 else np.eye(2)) @ (P if axis else np.eye(2))


def radial_profile(img: np.ndarray, nbins: int = 20, max_r: float | None = None) -> dict:
    """Azimuthal average. The default radius must reach the corners or mass is lost."""
    n = img.shape[0]; cy = cx = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - cy, xx - cx)
    rmax = max_r or float(np.hypot(cy, cx)) * 1.001
    edges = np.linspace(0.0, rmax, nbins + 1)
    prof, sums = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (r >= lo) & (r < hi)
        sums.append(float(img[sel].sum()))
        prof.append(float(img[sel].mean()) if sel.any() else 0.0)
    return {"mean_profile": prof, "mass_profile": sums, "edges": edges.tolist()}


def azimuthal_model(img: np.ndarray, nbins: int = 20) -> np.ndarray:
    n = img.shape[0]; cy = cx = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - cy, xx - cx)
    edges = np.linspace(0.0, float(np.hypot(cy, cx)) * 1.001, nbins + 1)
    model = np.zeros_like(img, dtype=float)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (r >= lo) & (r < hi)
        if sel.any():
            model[sel] = img[sel].mean()
    return model


def gradient_field(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference gradient, edge_order=1 (one-sided at the boundary).

    Defined explicitly so the operator is reproducible: no smoothing, no wrap,
    NaN/inf treated as missing, physical pixel scale is carried by the caller.
    """
    a = np.asarray(img, dtype=float)
    a = np.where(np.isfinite(a), a, np.nan)
    gy, gx = np.gradient(a, edge_order=1)
    return gy, gx


def gradient_agreement(mass_map: np.ndarray, ref_map: np.ndarray, mask=None) -> dict | None:
    """Compare normalised gradient fields of two maps.

    corr_magnitude: Pearson correlation of gradient magnitude (alignment of structure).
    cosine_similarity: mean cosine between gradient vectors (agreement of direction).
    Returns None when too few valid pixels exist; never substitutes zero.
    """
    m, s = norm(np.asarray(mass_map, float)), norm(np.asarray(ref_map, float))
    if mask is not None:
        m, s = m * mask, s * mask
    gy_m, gx_m = gradient_field(m)
    gy_s, gx_s = gradient_field(s)
    mag_m, mag_s = np.hypot(gy_m, gx_m), np.hypot(gy_s, gx_s)
    sel = np.isfinite(mag_m) & np.isfinite(mag_s) & (mag_m > 0) & (mag_s > 0)
    if int(sel.sum()) < 50:
        return None
    a, b = mag_m[sel], mag_s[sel]
    if a.std() == 0 or b.std() == 0:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    denom = a * b
    cos = float(np.mean((gy_m[sel] * gy_s[sel] + gx_m[sel] * gx_s[sel]) / denom))
    return {"corr_magnitude": round(corr, 6), "cosine_similarity": round(cos, 6),
            "n_pixels": int(sel.sum()), "operator": "np.gradient edge_order=1"}


def centroid(img: np.ndarray) -> tuple[float, float]:
    n = img.shape[0]; cy = cx = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - cy, xx - cx)
    sel = r <= float(np.hypot(cy, cx))
    w = np.where(sel, np.clip(img, 0, None), 0.0)
    tot = w.sum()
    if tot <= 0:
        return 0.0, 0.0
    return float((w * yy).sum() / tot - cy), float((w * xx).sum() / tot - cx)


def moments(img: np.ndarray) -> dict:
    """Axis ratio and position angle from the second moments of the light/mass."""
    n = img.shape[0]; cy = cx = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    w = np.clip(img, 0, None)
    tot = w.sum()
    if tot <= 0:
        return {"q": None, "pa_deg": None}
    dy, dx = yy - cy, xx - cx
    my, mx = (w * dy).sum() / tot, (w * dx).sum() / tot
    syy = (w * (dy - my) ** 2).sum() / tot
    sxx = (w * (dx - mx) ** 2).sum() / tot
    sxy = (w * (dy - my) * (dx - mx)).sum() / tot
    cov = np.array([[syy, sxy], [sxy, sxx]])
    evals, evecs = np.linalg.eigh(cov)
    major, minor = float(np.sqrt(max(evals[1], 0))), float(np.sqrt(max(evals[0], 0)))
    return {"q": round(minor / major, 5) if major > 0 else None,
            "pa_deg": round(float(math.degrees(math.atan2(evecs[0, 1], evecs[1, 1]))) % 180.0, 3)}


def read_member(tar: tarfile.TarFile, name: str):
    from astropy.io import fits
    try:
        fh = tar.extractfile(name)
    except KeyError:
        return None, None
    if fh is None:
        return None, None
    raw = fh.read()
    with fits.open(io.BytesIO(raw), memmap=False) as hdul:
        data = next((h.data for h in hdul if h.data is not None), None)
        header = hdul[0].header
        info = {k: header.get(k) for k in ("BUNIT", "CUNIT1", "CUNIT2", "CDELT1", "CDELT2",
                                           "CRPIX1", "CRPIX2", "CTYPE1", "CTYPE2", "NAXIS1", "NAXIS2")}
    if data is None:
        return None, info
    arr = np.asarray(data, float)
    return {"arr": arr, "header": info, "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "dtype": str(np.asarray(data).dtype),
            "nan_fraction": round(float(np.mean(~np.isfinite(arr))), 8)}, None


def process(sid: int, role: str, work: Path) -> dict:
    rec = {"subhalo": sid, "role": role}
    maps, err = None, None
    meta, status, detail = O.fetch_json(f"{O.API}/{O.RUN}/snapshots/{O.SNAPSHOT}/subhalos/{sid}/")
    if meta is None:
        return {"subhalo": sid, "role": role, "error": f"catalogue {status} {detail}"}
    cut = (meta.get("cutouts") or {}).get("subhalo") or f"{O.API}/{O.RUN}/snapshots/{O.SNAPSHOT}/subhalos/{sid}/cutout.hdf5"
    dest = work / f"c3b_{sid}.hdf5"
    dl = O.fetch_cutout(cut, dest)
    if dl.get("status") != 200:
        return {"subhalo": sid, "role": role, "error": f"cutout {dl.get('status')}"}
    import h5py
    with h5py.File(dest, "r") as h:
        p = h["PartType4"]
        pos = np.asarray(p["Coordinates"], float); mass = np.asarray(p["Masses"], float)
        ftime = np.asarray(p["GFM_StellarFormationTime"], float)
        attrs = {k: float(v) for k, v in h["Header"].attrs.items() if isinstance(v, (int, float, np.floating))}
    u = O.universe(attrs)
    origin = np.array([meta["pos_x"], meta["pos_y"], meta["pos_z"]], float) / u["hubble"] * u["scale_factor"]
    rel = pos / u["hubble"] * u["scale_factor"] - origin
    if u["box_kpc"] > 0:
        rel = rel - u["box_kpc"] * np.round(rel / u["box_kpc"])
    star = ftime > 0
    smass = mass[star] * u["mass_unit_msun"] / u["hubble"]
    srel = rel[star]
    part_maps = {}
    for v in O.VIEWS:
        out = O.project_cic(srel, smass, O.LOS[v])
        part_maps[v] = {"grid800": out["grid"], "down": O.downsample(out["grid"]),
                        "inside": out["mass_inside"], "total": float(smass.sum())}
    dest.unlink(missing_ok=True)

    arc = work / f"a3b_{sid}.tar.gz"
    from galfold.cohort import download
    download(product_url(sid, "atlas"), arc, retries=2, timeout=3600)
    sigma, optical, members, contract = {}, {}, {}, {}
    wanted = {}
    # select from the ACTUAL member names discovered in the archive, never by constructing them
    with tarfile.open(arc, "r:gz") as tar:
        all_names = [m.name for m in tar.getmembers() if m.isfile()]
    for name in all_names:
        info = classify_member(name)
        if not info or info["subhalo"] != sid or info["view"] not in O.VIEWS:
            continue
        if info["kind"] == "physical" and info["quantity"] == "stellarmass":
            wanted[name] = (info["view"], "stellarmass")
        elif info["kind"] == "optical" and info["instrument"] == "SDSS" and info["band"] in ("g", "r", "i"):
            wanted[name] = (info["view"], f"{info['band']}_{info['variant']}")
    with tarfile.open(arc, "r:gz") as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
        rec["members_total"] = len(names)
        rec["physical_products_present"] = sorted({Path(n).name.split("_", 2)[-1] for n in names
                                                   if any(f"_{p}.fits" in n for p in PHYS)})
        for full, (v, prod) in wanted.items():
            got, info = read_member(tar, full)
            if got is None:
                continue
            if prod == "stellarmass":
                sigma[v] = got["down" if False else "arr"]
                contract[v] = {"sha256": got["sha256"], "bytes": got["bytes"], "dtype": got["dtype"],
                               "nan_fraction": got["nan_fraction"], "header": got["header"]}
            else:
                optical[(v, prod)] = O.downsample(got["arr"])
    arc.unlink(missing_ok=True)
    if not sigma:
        return {**rec, "error": "no stellarmass members found", "members_total": rec.get("members_total")}

    rec["sigma_contract"] = contract
    rec["sigma_totals"] = {}
    for v in O.VIEWS:
        if v not in sigma:
            continue
        s800 = sigma[v]
        area_pc2 = 100.0 ** 2  # CDELT=100 pc
        total_msun = float(np.nansum(s800)) * area_pc2
        rec["sigma_totals"][v] = {"sum_msun": total_msun, "shape": list(s800.shape),
                                  "parttype4_total_msun": part_maps[v]["total"],
                                  "ratio": round(total_msun / part_maps[v]["total"], 5) if part_maps[v]["total"] else None}
        sigma[v] = O.downsample(s800)
        rec.setdefault("centring", {})[v] = {
            "sigma_centroid_px": dict(zip(("dy", "dx"), [round(c, 3) for c in centroid(sigma[v])])),
            "sigma_centroid_kpc": dict(zip(("dy", "dx"), [round(c * O.PIXEL_KPC * O.SUB, 3) for c in centroid(sigma[v])])),
            "parttype4_centroid_px": dict(zip(("dy", "dx"), [round(c, 3) for c in centroid(part_maps[v]["down"])])),
            "sigma_moments": moments(sigma[v]), "parttype4_moments": moments(part_maps[v]["down"]),
            "crpix": [contract[v]["header"].get("CRPIX1"), contract[v]["header"].get("CRPIX2")],
            "n_pix": contract[v]["header"].get("NAXIS1")}
    rec["part_maps"] = {v: part_maps[v]["down"] for v in O.VIEWS}
    rec["sigma_maps"] = sigma
    rec["optical"] = optical
    rec["inside_fraction"] = {v: round(part_maps[v]["inside"] / (part_maps[v]["total"] or 1.0), 6) for v in O.VIEWS}
    return rec


def main() -> int:
    work = Path("/tmp/r2s3b"); work.mkdir(parents=True, exist_ok=True)
    avail = {"schema": "galfold.stage3b.physical_map_availability/v1",
             "archive": "skirt_atlas2.tar.gz via product_url(sid,'atlas')",
             "physical_products": list(PHYS),
             "member_pattern": "<TNG><sid>_<VIEW>_<product>.fits (identifier may be zero-padded)",
             "galaxies": []}
    O.atomic_write(AVAIL, avail)

    # ---- Mission 4: effective transform equivalence (pure algebra)
    mats, classes = {}, {}
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in O.ROLLS:
                m = effective_matrix(axis, parity, roll)
                key = tuple(np.round(np.abs(m).ravel(), 4)) + (round(float(np.linalg.det(m)), 4),)
                mats[(axis, parity, roll)] = m
                classes.setdefault(key, []).append({"axis": axis, "parity": parity, "roll_deg": roll})
    rng = np.random.default_rng(11)
    probe_img = rng.normal(size=(WORK, WORK)) ** 2
    images = {}
    for (axis, parity, roll) in mats:
        images.setdefault(np.round(O.apply_hypothesis(probe_img, axis, parity, roll), 6).tobytes().hex(), []).append(
            {"axis": axis, "parity": parity, "roll_deg": roll})
    equiv = {"schema": "galfold.stage3b.effective_transform_equivalence/v1",
             "parameter_combinations": len(mats),
             "unique_effective_matrices_up_to_sign": len(classes),
             "unique_effective_images": len(images),
             "largest_classes": sorted((c for c in classes.values()), key=len, reverse=True)[:4],
             "interpretation": "members of one class are the same image-plane operation written with "
                               "different parameters; individual parameters are not identifiable",
             "matrix_example_class": [np.round(mats[(0, -1, 0)], 6).tolist(),
                                       np.round(mats[(1, 1, 90)], 6).tolist()]}
    O.atomic_write(EQUIV, equiv)

    results, valids = {}, {"schema": "galfold.stage3b.physical_map_validation/v1", "galaxies": []}
    for sid in O.CALIBRATION + O.VALIDATION:
        role = "calibration" if sid in O.CALIBRATION else "validation"
        try:
            rec = process(sid, role, work)
        except Exception as exc:  # noqa: BLE001
            rec = {"subhalo": sid, "role": role, "exception_class": type(exc).__name__,
                   "traceback": O.sanitise(traceback.format_exc())}
        if "part_maps" in rec:
            results[sid] = {"role": role, "mass": rec["part_maps"], "sigma": rec["sigma_maps"],
                            "optical": rec["optical"], "centring": rec.get("centring", {}),
                            "inside": rec["inside_fraction"], "sigma_totals": rec["sigma_totals"]}
        valids["galaxies"].append({k: v for k, v in rec.items()
                                   if k in ("subhalo", "role", "sigma_contract", "sigma_totals", "centring",
                                            "error", "exception_class", "traceback", "members_total",
                                            "physical_products_present", "inside_fraction")})
        avail["galaxies"].append({"subhalo": sid, "role": role, "members_total": rec.get("members_total"),
                                  "physical_products_present": len(rec.get("physical_products_present") or []),
                                  "stellarmass_views": sorted(rec.get("sigma_contract", {})) })
        O.atomic_write(AVAIL, avail); O.atomic_write(VALID, valids)
        print(f"{role} {sid}: sigma={sorted(rec.get('sigma_contract', {}))} err={rec.get('error')}", flush=True)

    # ---- Missions 3/5: fit on Sigma_star, validate on Sigma_star and on optical
    cal = {s: d for s, d in results.items() if d["role"] == "calibration"}
    val = {s: d for s, d in results.items() if d["role"] == "validation"}
    scores = {}
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in O.ROLLS:
                vals = []
                for d in cal.values():
                    for v in ("O1", "O2", "O3", "O4"):
                        if v in d["sigma"]:
                            vals.append(O.correlate(O.apply_hypothesis(d["mass"][v], axis, parity, roll), d["sigma"][v]))
                if vals:
                    scores[(axis, parity, roll)] = float(np.mean(vals))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best = ranked[0][0] if ranked else None
    canon = {}
    for k, s in scores.items():
        key = tuple(np.round(np.abs(effective_matrix(*k)).ravel(), 4))
        canon.setdefault(key, []).append((k, s))
    best_per_class = sorted(((max(v, key=lambda kv: kv[1]) for v in canon.values())), key=lambda kv: -kv[1])

    def score(subset, views=("O1", "O2", "O3", "O4"), ref="sigma", variant=None):
        per = {}
        for sid, d in subset.items():
            corrs = []
            for v in views:
                if ref == "sigma" and v in d["sigma"]:
                    corrs.append(O.correlate(O.apply_hypothesis(d["mass"][v], *best), d["sigma"][v]))
                elif ref == "optical" and (v, variant) in d["optical"]:
                    corrs.append(O.correlate(O.apply_hypothesis(d["mass"][v], *best), d["optical"][(v, variant)]))
            per[str(sid)] = {"mean": round(float(np.mean(corrs)), 6) if corrs else None}
        agg = [v["mean"] for v in per.values() if v["mean"] is not None]
        return per, (round(float(np.mean(agg)), 6) if agg else None)

    def gradient_agreement_set(subset, views=("O1", "O2", "O3", "O4")):
        per, vals, cosines = {}, [], []
        for sid, d in subset.items():
            rec = {}
            for v in views:
                if v not in d["sigma"]:
                    continue
                got = gradient_agreement(O.apply_hypothesis(d["mass"][v], *best), d["sigma"][v])
                if got:
                    rec[v] = got; vals.append(got["corr_magnitude"]); cosines.append(got["cosine_similarity"])
            per[str(sid)] = rec
        return {"per_galaxy": per,
                "mean_corr_magnitude": round(float(np.mean(vals)), 6) if vals else None,
                "mean_cosine": round(float(np.mean(cosines)), 6) if cosines else None,
                "n_galaxies_scored": len([p for p in per.values() if p])}

    def galaxy_bootstrap(subset_cal, subset_val, n_draw=2000, seed=13):
        """Resample GALAXIES (not pixels) with replacement to get score uncertainty."""
        rng = np.random.default_rng(seed)
        cal_means = {}
        for sid, d in subset_cal.items():
            cs = [O.correlate(O.apply_hypothesis(d["mass"][v], *best), d["sigma"][v])
                  for v in ("O1", "O2", "O3", "O4") if v in d["sigma"]]
            cal_means[sid] = float(np.mean(cs)) if cs else None
        vals = [v for v in cal_means.values() if v is not None]
        if len(vals) < 3:
            return {"error": "insufficient calibration galaxies"}
        draws = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n_draw)]
        return {"n_galaxies": len(vals), "n_draws": n_draw,
                "calibration_mean": round(float(np.mean(vals)), 6),
                "bootstrap_sd": round(float(np.std(draws)), 6),
                "percentiles_5_50_95": [round(float(np.percentile(draws, q)), 6) for q in (5, 50, 95)],
                "per_galaxy": {k: (round(v, 6) if v is not None else None) for k, v in cal_means.items()},
                "note": "resampling unit is the galaxy; pixels are not independent samples"}

    def radial_baseline(subset, views=("O1", "O2", "O3", "O4")):
        """How much of the correlation a purely azimuthally-symmetric model reproduces."""
        raw, radial, resid = [], [], []
        for d in subset.values():
            for v in views:
                if v not in d["sigma"]:
                    continue
                m = O.apply_hypothesis(d["mass"][v], *best)
                s = d["sigma"][v]
                raw.append(O.correlate(m, s))
                radial.append(O.correlate(azimuthal_model(m), s))
                mr = O.norm(m) - O.norm(azimuthal_model(m))
                sr = O.norm(s) - O.norm(azimuthal_model(s))
                resid.append(O.correlate(mr, sr))
        mean = lambda xs: round(float(np.mean(xs)), 6) if xs else None
        return {"raw_corr": mean(raw), "radial_model_corr": mean(radial), "residual_corr": mean(resid)}

    def mismatched_control(subset, views=("O1", "O2")):
        sids = list(subset)
        vals = []
        for a, b in zip(sids, sids[1:] + sids[:1]):
            for v in views:
                if v in subset[a]["sigma"] and v in subset[b]["sigma"]:
                    vals.append(O.correlate(O.apply_hypothesis(subset[a]["mass"][v], *best), subset[b]["sigma"][v]))
        return round(float(np.mean(vals)), 6) if vals else None

    comparison = {"schema": "galfold.stage3b.parttype4_vs_sigmastar/v1",
                  "reference": "DR2 stellarmass.fits (physical map, not optical intensity)",
                  "hypotheses_evaluated": len(scores),
                  "best": {"axis": best[0], "parity": best[1], "roll_deg": best[2],
                           "score": round(ranked[0][1], 6)} if best else None,
                  "best_distinct_transform": {"params": best_per_class[0][0], "score": round(best_per_class[0][1], 6),
                                              "margin_to_next_distinct": round(best_per_class[0][1] - best_per_class[1][1], 6)
                                              if len(best_per_class) > 1 else None},
                  "galaxies": {str(s): {"role": d["role"], "sigma_totals": d["sigma_totals"],
                                        "inside_fraction": d["inside"], "centring": d["centring"]}
                               for s, d in results.items()}}
    if best:
        cp, ca = score(cal); vp, va = score(val)
        comparison["calibration_sigma"] = {"per_galaxy": cp, "aggregate": ca}
        comparison["validation_sigma"] = {"per_galaxy": vp, "aggregate": va,
                                          "transfer_gap": round(ca - va, 6) if (ca is not None and va is not None) else None}
        comparison["radial_baseline"] = {"calibration": radial_baseline(cal), "validation": radial_baseline(val)}
        comparison["band_diagnostics"] = {f"{b}": {"calibration": score(cal, ref="optical", variant=b)[1],
                                                   "validation": score(val, ref="optical", variant=b)[1]}
                                          for b in BANDS}
        try:
            comparison["gradient_agreement"] = {"calibration": gradient_agreement_set(cal),
                                                "validation": gradient_agreement_set(val),
                                                "note": "mass gradient vs published stellar-mass-map gradient"}
        except Exception as exc:  # noqa: BLE001
            comparison["gradient_agreement"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            comparison["bootstrap"] = galaxy_bootstrap(cal, val)
        except Exception as exc:  # noqa: BLE001
            comparison["bootstrap"] = {"error": f"{type(exc).__name__}: {exc}"}
        comparison["mismatched_galaxy_control"] = {"calibration": mismatched_control(cal),
                                                   "validation": mismatched_control(val)}
        antipodal = {}
        for sid, d in results.items():
            s4, s5 = d["sigma"].get("O4"), d["sigma"].get("O5")
            m4, m5 = d["mass"].get("O4"), d["mass"].get("O5")
            antipodal[str(sid)] = {
                "published_corr_direct": round(O.correlate(s4, s5), 6) if s4 is not None and s5 is not None else None,
                "published_corr_mirror_x": round(O.correlate(s4, s5[:, ::-1]), 6) if s4 is not None else None,
                "parttype4_corr_direct": round(O.correlate(m4, m5), 6) if m4 is not None else None,
                "parttype4_corr_mirror_x": round(O.correlate(m4, m5[:, ::-1]), 6) if m4 is not None else None}
        comparison["o4_o5"] = {"per_galaxy": antipodal,
                               "note": "published-map check is independent of our projection code; the "
                                       "PartType4 check only exercises our own algebra",
                               "los_sign": "unresolved"}
        offs = [[v["sigma_centroid_px"]["dy"], v["sigma_centroid_px"]["dx"]]
                for d in results.values() for v in d["centring"].values() if "sigma_centroid_px" in v]
        if offs:
            arr = np.array(offs)
            comparison["centring_summary"] = {"n": len(offs), "mean_px": np.round(arr.mean(0), 3).tolist(),
                                              "mean_kpc": np.round(arr.mean(0) * O.PIXEL_KPC * O.SUB, 3).tolist(),
                                              "max_abs_px": float(np.abs(arr).max())}
    O.atomic_write(COMPARE, comparison)
    print(json.dumps({k: comparison.get(k) for k in ("hypotheses_evaluated", "best_distinct_transform")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
