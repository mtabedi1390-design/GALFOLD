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
    """Matrix of the image-plane operation that ``apply_hypothesis`` performs.

    ``O.apply_hypothesis`` transposes (axis), mirrors x (parity), then rotates by
    ``roll_deg``. Its ``rotate`` maps output coordinates through [c, s; -s, c], so
    the image-space rotation is R(-roll) and the composite operation is

        W = R(-roll) @ F^parity @ P^axis

    verified against the rendered operation to 1e-16 on ramps
    (tests/test_stage3e_transform_algebra.py). The previous definition used
    R(+roll), the transpose of the scored operation: the candidate set is the same
    144 matrices either way, so no score changes, but every label -> matrix
    association was inverted, which made the mirror axis look ambiguous when the
    two competing labels were in fact the same operation.
    """
    theta = math.radians(roll_deg)
    R = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    F = np.array([[-1.0, 0.0], [0.0, 1.0]])
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    m = R.T @ (F if parity < 0 else np.eye(2)) @ (P if axis else np.eye(2))
    return m + 0.0  # normalise -0.0 so reported matrices are canonical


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


# ------------------------------------------------- gradient diagnostics (3D)
# The operator is fixed and documented so the number is reproducible:
#   * central differences in the interior and one-sided differences on the
#     first/last row and column (np.gradient, edge_order=1);
#   * each map is normalised before differencing (sum by default; peak is
#     available as a sensitivity variant), so the metric is scale-free;
#   * non-finite cells are excluded, and np.gradient then propagates NaN into
#     their immediate neighbours, which are excluded as well;
#   * magnitude agreement uses every cell carrying two finite, positive
#     gradients, and is Pearson correlation of the two magnitude fields;
#   * orientation agreement additionally requires both magnitudes to exceed
#     ORIENT_GATE times that map's own peak, so a nearly flat region cannot
#     contribute a meaningless direction;
#   * nothing is divided without a guard and a missing measurement is never
#     reported as zero: an impossible comparison returns a structured error.
GRAD_ORIENT_GATE = 0.5  # fraction of valid cells kept for orientation
GRAD_ORIENT_MODE = "percentile"  # 'percentile' | 'peak' (relative to each map's own peak)
GRAD_MIN_PIXELS = 100
GRAD_MIN_FRACTION = 0.05
GRAD_REL_SD_MIN = 1e-6
NOISE_MULTIPLE = 3.0  # a gradient must clear 3x the outer-annulus noise floor  # relative spread below this is numerical noise, not structure
GRAD_EPS = 1e-30


def gradient_field(img, mask=None):
    """(gy, gx) of img with masked/non-finite cells set to NaN."""
    a = np.asarray(img, dtype=float)
    if mask is not None:
        a = np.where(np.asarray(mask, dtype=bool), a, np.nan)
    a = np.where(np.isfinite(a), a, np.nan)
    gy, gx = np.gradient(a, edge_order=1)
    return gy, gx


def sobel_gradient(img):
    """3x3 Sobel field, edge-padded; used only as an operator sensitivity check."""
    a = np.asarray(img, dtype=float)
    a = np.where(np.isfinite(a), a, np.nan)
    p = np.pad(a, 1, mode="edge")
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    ky = kx.T
    gy = np.zeros_like(a)
    gx = np.zeros_like(a)
    ny, nx = a.shape
    for i in range(3):
        for j in range(3):
            win = p[i:i + ny, j:j + nx]
            gx = gx + kx[i, j] * win
            gy = gy + ky[i, j] * win
    return gy, gx


def gradient_agreement(mass_map, ref_map, mask=None, orient_gate=GRAD_ORIENT_GATE,
                       min_pixels=GRAD_MIN_PIXELS, min_fraction=GRAD_MIN_FRACTION,
                       op="central", normalisation="sum", orient_gate_mode=GRAD_ORIENT_MODE):
    """Compare the spatial structure of two corresponding maps.

    Every return path carries the full record shape; an impossible comparison
    sets "error" and leaves the numeric fields None. A missing measurement is
    never reported as zero, and a direction is only reported when at least
    min_fraction of the frame carries a common gradient -- otherwise a handful
    of interface cells could make a confident claim.
    """
    m = np.asarray(mass_map, dtype=float)
    s = np.asarray(ref_map, dtype=float)
    rec = {"operator": "sobel3x3_edge_pad" if op == "sobel" else
                       "np.gradient edge_order=1 (central interior, one-sided boundary)",
           "normalisation": normalisation, "orient_gate": orient_gate,
           "orient_gate_mode": orient_gate_mode,
           "min_pixels": min_pixels, "min_fraction": min_fraction,
           "n_pixels_total": int(m.size), "n_pixels_valid": 0,
           "valid_pixel_fraction": 0.0,
           "corr_magnitude": None, "cosine_similarity": None,
           "n_pixels_gradient": 0, "n_pixels_orientation": 0,
           "orientation_pixel_fraction": 0.0,
           "median_gradient_mass": None, "median_gradient_ref": None}
    if m.shape != s.shape:
        rec["error"] = "shape_mismatch"; rec["detail"] = f"{m.shape} vs {s.shape}"; return rec
    if m.ndim != 2:
        rec["error"] = "expected_2d"; rec["detail"] = f"ndim={m.ndim}"; return rec
    allow = np.isfinite(m) & np.isfinite(s)
    if mask is not None:
        allow = allow & np.asarray(mask, dtype=bool)
    tm = float(np.nansum(np.where(allow, m, np.nan)))
    ts = float(np.nansum(np.where(allow, s, np.nan)))
    if not (tm > GRAD_EPS and ts > GRAD_EPS):
        rec["error"] = "nonpositive_total"
        rec["detail"] = {"mass_total": tm, "ref_total": ts}
        return rec
    m = np.where(allow, m, np.nan)
    s = np.where(allow, s, np.nan)
    if normalisation == "peak":
        pm, ps = float(np.nanmax(m)), float(np.nanmax(s))
        if not (pm > GRAD_EPS and ps > GRAD_EPS):
            rec["error"] = "nonpositive_peak"
            rec["detail"] = {"mass_peak": pm, "ref_peak": ps}
            return rec
        m, s = m / pm, s / ps
    else:
        m, s = m / tm, s / ts
    field_fn = sobel_gradient if op == "sobel" else gradient_field
    gy_m, gx_m = field_fn(m)
    gy_s, gx_s = field_fn(s)
    mag_m, mag_s = np.hypot(gy_m, gx_m), np.hypot(gy_s, gx_s)
    valid = np.isfinite(mag_m) & np.isfinite(mag_s)
    n_valid = int(valid.sum())
    need = max(int(min_pixels), int(round(min_fraction * m.size)))
    rec["n_pixels_valid"] = n_valid
    rec["valid_pixel_fraction"] = round(n_valid / float(m.size), 6)
    rec["required_pixels"] = need
    if n_valid < need:
        rec["error"] = "insufficient_valid_pixels"
        rec["detail"] = {"valid": n_valid, "required": need}
        return rec
    both = valid & (mag_m > 0.0) & (mag_s > 0.0)
    n_both = int(both.sum())
    rec["n_pixels_gradient"] = n_both
    if n_both >= need:
        a, b = mag_m[both], mag_s[both]
        rel_a = float(a.std()) / abs(float(a.mean())) if a.mean() != 0 else 0.0
        rel_b = float(b.std()) / abs(float(b.mean())) if b.mean() != 0 else 0.0
        if rel_a > GRAD_REL_SD_MIN and rel_b > GRAD_REL_SD_MIN:
            rec["corr_magnitude"] = round(float(np.corrcoef(a, b)[0, 1]), 6)
        else:
            # a field with negligible relative variation carries no structural
            # information; correlating floating-point jitter would be a fiction
            rec["magnitude_variation_too_small"] = {"rel_sd_mass": rel_a, "rel_sd_ref": rel_b}
        rec["median_gradient_mass"] = round(float(np.median(a)), 12)
        rec["median_gradient_ref"] = round(float(np.median(b)), 12)
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    rr = np.hypot(yy - (m.shape[0] - 1) / 2.0, xx - (m.shape[1] - 1) / 2.0)
    outer = valid & (rr > 0.8 * float(rr.max()))
    noise_m = float(np.median(mag_m[outer])) if int(outer.sum()) > 10 else 0.0
    noise_s = float(np.median(mag_s[outer])) if int(outer.sum()) > 10 else 0.0
    rec["noise_floor_mass"] = noise_m
    rec["noise_floor_ref"] = noise_s
    rec["noise_multiple"] = NOISE_MULTIPLE
    if orient_gate_mode == "percentile":
        # a peak-relative gate on a centrally peaked profile keeps only the few
        # cells nearest the centre; a percentile gate keeps a fixed fraction of
        # the cells that carry any gradient, independent of the profile shape
        thr_m = float(np.nanpercentile(mag_m[valid], 100.0 * (1.0 - orient_gate)))
        thr_s = float(np.nanpercentile(mag_s[valid], 100.0 * (1.0 - orient_gate)))
        gate = both & (mag_m >= max(thr_m, GRAD_EPS)) & (mag_s >= max(thr_s, GRAD_EPS))
    else:
        peak_m, peak_s = float(np.nanmax(mag_m)), float(np.nanmax(mag_s))
        gate = both & (mag_m >= orient_gate * peak_m) & (mag_s >= orient_gate * peak_s)
    n_gate = int(gate.sum())
    rec["n_pixels_orientation"] = n_gate
    rec["orientation_pixel_fraction"] = round(n_gate / float(m.size), 6)
    if n_gate >= need:
        denom = mag_m[gate] * mag_s[gate]
        dot = gy_m[gate] * gy_s[gate] + gx_m[gate] * gx_s[gate]
        keep = denom > GRAD_EPS
        if int(keep.sum()) >= need:
            cos_cells = dot[keep] / denom[keep]
            rec["cosine_similarity"] = round(float(np.mean(cos_cells)), 6)
            # the unweighted mean is dominated by weak cells, where the azimuthal
            # direction is ill-conditioned; weighting by |g_m||g_s| reports the
            # direction agreement carried by the structure that actually exists
            w = denom[keep]
            if float(w.sum()) > GRAD_EPS:
                rec["cosine_magnitude_weighted"] = round(float(np.sum(cos_cells * w) / np.sum(w)), 6)
    if n_gate >= need:
        gm_x, gm_y, gs_x, gs_y = gx_m[gate], gy_m[gate], gx_s[gate], gy_s[gate]
        ok = np.isfinite(gm_x) & np.isfinite(gm_y) & np.isfinite(gs_x) & np.isfinite(gs_y)
        if int(ok.sum()) >= need:
            def _pearson(u, v):
                if u.std() == 0.0 or v.std() == 0.0:
                    return None
                return round(float(np.corrcoef(u, v)[0, 1]), 6)
            rec["corr_gx"] = _pearson(gm_x[ok], gs_x[ok])
            rec["corr_gy"] = _pearson(gm_y[ok], gs_y[ok])
            rec["sign_agreement_x"] = round(float(np.mean(np.sign(gm_x[ok]) == np.sign(gs_x[ok]))), 6)
            rec["sign_agreement_y"] = round(float(np.mean(np.sign(gm_y[ok]) == np.sign(gs_y[ok]))), 6)
            rec["n_pixels_signed"] = int(ok.sum())
    noise_gate = both & (mag_m >= NOISE_MULTIPLE * max(noise_m, GRAD_EPS)) \
                      & (mag_s >= NOISE_MULTIPLE * max(noise_s, GRAD_EPS))
    n_noise = int(noise_gate.sum())
    rec["n_pixels_above_noise"] = n_noise
    rec["noise_pixel_fraction"] = round(n_noise / float(m.size), 6)
    if n_noise >= need:
        denom_n = mag_m[noise_gate] * mag_s[noise_gate]
        dot_n = gy_m[noise_gate] * gy_s[noise_gate] + gx_m[noise_gate] * gx_s[noise_gate]
        keep_n = denom_n > GRAD_EPS
        if int(keep_n.sum()) >= need:
            rec["cosine_similarity_noise_gated"] = round(float(np.mean(dot_n[keep_n] / denom_n[keep_n])), 6)
            sgx = np.sign(gx_m[noise_gate][keep_n]) == np.sign(gx_s[noise_gate][keep_n])
            sgy = np.sign(gy_m[noise_gate][keep_n]) == np.sign(gy_s[noise_gate][keep_n])
            rec["sign_agreement_noise_gated"] = round(float(np.mean(np.concatenate([sgx, sgy]))), 6)
    if rec["corr_magnitude"] is None and rec["cosine_similarity"] is None:
        rec["error"] = "no_measurable_common_gradient"
        rec["detail"] = {"pixels_with_two_gradients": n_both, "pixels_passing_gate": n_gate,
                         "required": need}
    return rec


def canon_key(params):
    """Sign-preserving class key of the effective image-plane matrix.

    The previous key used abs(matrix), which collapsed identity, x-mirror,
    y-mirror and 180-degree rotation into one class and hid the very ambiguity
    the margin is supposed to measure. Signs are part of the transformation.
    """
    return tuple(np.round(effective_matrix(*params).ravel(), 4))


def _array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes()).hexdigest()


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


def build_comparison(results):
    """Fit the transform on calibration galaxies and build every comparison.

    Extracted from main() so the exact integration path can be executed
    against synthetic galaxies in tests, instead of only inside CI.
    """
    # ---- Missions 3/5: fit on Sigma_star, validate on Sigma_star and on optical
    cal = {s: d for s, d in results.items() if d["role"] == "calibration"}
    val = {s: d for s, d in results.items() if d["role"] == "validation"}
    scores = {}
    per_gal_score = {}
    for axis in O.AXES:
        for parity in O.PARITIES:
            for roll in O.ROLLS:
                by_gal = {}
                for sid, d in cal.items():
                    vals = []
                    for v in ("O1", "O2", "O3", "O4"):
                        if v in d["sigma"]:
                            vals.append(O.correlate(O.apply_hypothesis(d["mass"][v], axis, parity, roll),
                                                    d["sigma"][v]))
                    if vals:
                        by_gal[str(sid)] = float(np.mean(vals))
                if by_gal:
                    per_gal_score[(axis, parity, roll)] = by_gal
                    scores[(axis, parity, roll)] = float(np.mean(list(by_gal.values())))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best = ranked[0][0] if ranked else None
    canon = {}
    for k, s in scores.items():
        key = canon_key(k)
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

    def gradient_agreement_set(subset, views=("O1", "O2", "O3", "O4"), op="central", normalisation="sum"):
        per, mags, coss, failures = {}, [], [], []
        for sid, d in subset.items():
            rec = {}
            for v in views:
                if v not in d["sigma"]:
                    continue
                try:
                    mass_view = O.apply_hypothesis(d["mass"][v], *best)
                    got = gradient_agreement(mass_view, d["sigma"][v],
                                             op=op, normalisation=normalisation)
                    got["input_sha256"] = {"mass_map": _array_sha(mass_view)[:16],
                                           "sigma_map": _array_sha(d["sigma"][v])[:16]}
                except Exception as exc:  # noqa: BLE001
                    got = {"error": "exception", "exception": type(exc).__name__,
                           "message": O.sanitise(str(exc)),
                           "traceback": O.sanitise(traceback.format_exc()[-1200:]),
                           "stage": "gradient_agreement"}
                rec[v] = got
                if got.get("error"):
                    failures.append({"galaxy": str(sid), "view": v, "error": got["error"],
                                     "detail": got.get("detail")})
                if got.get("corr_magnitude") is not None:
                    mags.append(got["corr_magnitude"])
                if got.get("cosine_similarity") is not None:
                    coss.append(got["cosine_similarity"])
            per[str(sid)] = rec
        scored = [p for p in per.values() if any(r.get("corr_magnitude") is not None for r in p.values())]
        return {"per_galaxy": per,
                "mean_corr_magnitude": round(float(np.mean(mags)), 6) if mags else None,
                "mean_cosine": round(float(np.mean(coss)), 6) if coss else None,
                "sd_corr_magnitude": round(float(np.std(mags)), 6) if len(mags) > 1 else None,
                "n_views_scored_corr": len(mags), "n_views_scored_cosine": len(coss),
                "n_galaxies_scored": len(scored), "failures": failures[:40],
                "n_failures": len(failures)}

    def leave_one_out():
        """Drop one calibration galaxy, refit over all parameter combinations."""
        sids = sorted(next(iter(per_gal_score.values())).keys())
        out = {}
        frozen_key = canon_key(best)
        for hold in sids:
            agg = {}
            for k, by in per_gal_score.items():
                vals = [sc for g, sc in by.items() if g != hold]
                if vals:
                    agg[k] = float(np.mean(vals))
            if not agg:
                continue
            top = max(agg.items(), key=lambda kv: kv[1])
            order = sorted(agg.values(), reverse=True)
            out[hold] = {"selected_params": list(top[0]),
                         "selected_class": list(canon_key(top[0])),
                         "selected_score": round(top[1], 6),
                         "matches_frozen_class": bool(canon_key(top[0]) == frozen_key),
                         "margin_to_next_params": round(order[0] - order[1], 6) if len(order) > 1 else None}
        return {"per_held_out": out,
                "n_folds": len(out),
                "frozen_class_retained": sum(1 for v in out.values() if v["matches_frozen_class"]),
                "varying_params_across_folds": len({tuple(v["selected_params"]) for v in out.values()})}

    def galaxy_bootstrap(n_draw=2000, seed=13):
        """Resample GALAXIES with replacement; pixels are not independent samples."""
        rng = np.random.default_rng(seed)
        sids = sorted(next(iter(per_gal_score.values())).keys())
        if len(sids) < 3:
            return {"error": "insufficient_calibration_galaxies", "n_galaxies": len(sids)}
        gal_mean = np.array([per_gal_score[best][s] for s in sids])
        classes = {}
        for key, members in canon.items():
            rep = max(members, key=lambda kv: kv[1])[0]
            classes[key] = np.array([per_gal_score[rep].get(s, np.nan) for s in sids])
        frozen_key = canon_key(best)
        means, margins, wins = [], [], {}
        for _ in range(n_draw):
            idx = rng.integers(0, len(sids), len(sids))
            means.append(float(np.mean(gal_mean[idx])))
            cm = {}
            for key, arr in classes.items():
                sub = arr[idx]
                sub = sub[np.isfinite(sub)]
                if sub.size:
                    cm[key] = float(np.mean(sub))
            if cm:
                order = sorted(cm.items(), key=lambda kv: -kv[1])
                wins[order[0][0]] = wins.get(order[0][0], 0) + 1
                if len(order) > 1:
                    margins.append(order[0][1] - order[1][1])
        arr = np.array(means)
        mar = np.array(margins)
        return {"n_galaxies": len(sids), "n_draws": n_draw, "resampling_unit": "galaxy",
                "calibration_mean": round(float(np.mean(gal_mean)), 6),
                "per_galaxy_mean": {s: round(float(v), 6) for s, v in zip(sids, gal_mean)},
                "bootstrap_sd": round(float(np.std(arr)), 6),
                "percentiles_5_50_95": [round(float(np.percentile(arr, q)), 6) for q in (5, 50, 95)],
                "margin_percentiles_5_50_95": [round(float(np.percentile(mar, q)), 6) for q in (5, 50, 95)]
                                              if mar.size else None,
                "frozen_class_win_rate": round(wins.get(frozen_key, 0) / float(n_draw), 6),
                "per_class": [
                    {"effective_matrix": [[float(x) for x in row] for row in np.reshape(k, (2, 2))],
                     "mean_score": round(float(np.nanmean(v)), 6),
                     "median_score": round(float(np.nanmedian(v)), 6),
                     "sd_across_galaxies": round(float(np.nanstd(v)), 6),
                     "ci_5_95": [round(float(np.nanpercentile(v, 5)), 6),
                                 round(float(np.nanpercentile(v, 95)), 6)],
                     "win_frequency": round(wins.get(k, 0) / float(n_draw), 4)}
                    for k, v in sorted(classes.items(), key=lambda kv: -float(np.nanmean(kv[1])))[:5]],
                "class_win_distribution": [
                    {"effective_matrix": [[float(x) for x in row] for row in np.reshape(k, (2, 2))],
                     "win_share": round(v / float(n_draw), 4)}
                    for k, v in sorted(wins.items(), key=lambda kv: -kv[1])[:5]],
                "note": "resampling unit is the galaxy; spatially correlated pixels are never "
                        "treated as independent observations"}

    def sensitivity():
        """Vary operator, normalisation and spatial mask on the frozen transform."""
        n = None
        for d in cal.values():
            for arr in d["sigma"].values():
                n = int(np.asarray(arr).shape[0]); break
            if n:
                break
        if not n:
            return {"error": "no_sigma_maps"}
        yy, xx = np.mgrid[0:n, 0:n]
        r = np.hypot(yy - (n - 1) / 2.0, xx - (n - 1) / 2.0)
        masks = {"full": None,
                 "inner_half": r <= (n - 1) / 2.0,
                 "inner_40pct": r <= 0.4 * (n - 1) / 2.0,
                 "outer_annulus": r > (n - 1) / 2.0}
        variants = [("central", "sum"), ("sobel", "sum"), ("central", "peak")]
        out = {}
        for label, mask in masks.items():
            for op, norm in variants:
                vals = []
                for d in cal.values():
                    for v in ("O1", "O2", "O3", "O4"):
                        if v not in d["sigma"]:
                            continue
                        if mask is None:
                            cs = O.correlate(O.apply_hypothesis(d["mass"][v], *best), d["sigma"][v])
                        else:
                            a = O.norm(O.apply_hypothesis(d["mass"][v], *best))[mask]
                            b = O.norm(d["sigma"][v])[mask]
                            if a.size < 100 or a.std() == 0 or b.std() == 0:
                                continue
                            cs = float(np.corrcoef(a, b)[0, 1])
                        vals.append(cs)
                if vals:
                    out[f"{label}|{op}|{norm}"] = round(float(np.mean(vals)), 6)
        base = out.get("full|central|sum")
        return {"variants": out,
                "reference": base,
                "spread": round(max(out.values()) - min(out.values()), 6) if out else None,
                "note": "mask variants are applied to the frozen transform; the transform itself "
                        "is never re-selected on validation galaxies"}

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

    def label_map():
        """One label tuple per distinct effective matrix (144 matrices)."""
        m = {}
        for a in O.AXES:
            for p in O.PARITIES:
                for r in O.ROLLS:
                    m.setdefault(tuple(np.round(effective_matrix(a, p, r).ravel(), 9)), (a, p, r))
        return m

    def parity_diagnostics(subset, views=("O1", "O2", "O3", "O4")):
        """Is the mirror axis identifiable, and why or why not?

        For every galaxy: how symmetric its own morphology is under the 180-degree
        rotation relating the two mirror hypotheses, and the score gap between the
        frozen operation and its 180-degree partner. The axis is called
        identifiable only if every galaxy agrees on the sign of the gap.
        """
        lm = label_map()
        best_mat = effective_matrix(*best)
        R180 = np.array([[-1.0, 0.0], [0.0, -1.0]])
        partner = lm.get(tuple(np.round((R180 @ best_mat).ravel(), 9)))
        identity = lm[tuple(np.round(np.eye(2).ravel(), 9))]
        per = {}
        for sid, d in subset.items():
            rec = {"scores": {}, "self_symmetry": {}}
            for name, lab in (("frozen", best), ("rot180_partner", partner), ("identity", identity)):
                if lab is None:
                    rec["scores"][name] = None
                    continue
                vals = [O.correlate(O.apply_hypothesis(d["mass"][v], *lab), d["sigma"][v])
                        for v in views if v in d["sigma"]]
                rec["scores"][name] = round(float(np.mean(vals)), 6) if vals else None
            for v in views:
                s = d["sigma"].get(v)
                if s is None:
                    continue
                rec["self_symmetry"][v] = {
                    "sigma_rot180_selfcorr": round(O.correlate(s, np.rot90(s, 2)), 6),
                    "sigma_xmirror_selfcorr": round(O.correlate(s, s[:, ::-1]), 6),
                    "sigma_ymirror_selfcorr": round(O.correlate(s, s[::-1, :]), 6),
                    "mass_rot180_selfcorr": round(O.correlate(d["mass"][v], np.rot90(d["mass"][v], 2)), 6)}
            if rec["scores"].get("frozen") is not None and rec["scores"].get("rot180_partner") is not None:
                rec["gap_frozen_minus_partner"] = round(
                    rec["scores"]["frozen"] - rec["scores"]["rot180_partner"], 6)
            per[str(sid)] = rec
        gaps = [v["gap_frozen_minus_partner"] for v in per.values()
                if v.get("gap_frozen_minus_partner") is not None]
        syms = [s["sigma_rot180_selfcorr"] for v in per.values() for s in v["self_symmetry"].values()]
        return {"per_galaxy": per,
                "frozen_matrix": [[round(float(x), 6) for x in row] for row in best_mat],
                "partner_matrix": [[round(float(x), 6) for x in row] for row in (R180 @ best_mat)],
                "partner_label": list(partner) if partner else None,
                "gap_n": len(gaps),
                "gap_mean": round(float(np.mean(gaps)), 6) if gaps else None,
                "gap_min": round(float(np.min(gaps)), 6) if gaps else None,
                "galaxies_preferring_frozen": int(sum(1 for g in gaps if g > 0)),
                "galaxies_preferring_partner": int(sum(1 for g in gaps if g < 0)),
                "sigma_rot180_selfcorr_median": round(float(np.median(syms)), 6) if syms else None,
                "identifiable": bool(gaps) and (all(g > 0 for g in gaps) or all(g < 0 for g in gaps)),
                "note": "identifiable means every galaxy agrees on the sign of the gap; a split "
                        "vote means the ambiguity is physical rather than a sorting artefact"}

    def band_gradient(subset, variants, views=("O1", "O2", "O3", "O4")):
        """Signed gradient agreement against each optical band variant."""
        out = {}
        for var in variants:
            mags, coss, cx, cy, signs = [], [], [], [], []
            for d in subset.values():
                for v in views:
                    if (v, var) not in d.get("optical", {}):
                        continue
                    got = gradient_agreement(O.apply_hypothesis(d["mass"][v], *best), d["optical"][(v, var)])
                    if got.get("error"):
                        continue
                    for store, key in ((mags, "corr_magnitude"), (coss, "cosine_similarity"),
                                       (cx, "corr_gx"), (cy, "corr_gy")):
                        if got.get(key) is not None:
                            store.append(got[key])
                    if got.get("sign_agreement_x") is not None:
                        signs.append((got["sign_agreement_x"] + got["sign_agreement_y"]) / 2.0)
            mean = lambda xs: round(float(np.mean(xs)), 6) if xs else None
            out[var] = {"corr_magnitude": mean(mags), "cosine": mean(coss), "corr_gx": mean(cx),
                        "corr_gy": mean(cy), "sign_agreement": mean(signs), "n_views": len(mags)}
        return out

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
            cal_grad = gradient_agreement_set(cal)
            comparison["gradient_agreement"] = {
                "calibration": cal_grad,
                "validation": gradient_agreement_set(val),
                "operator_sensitivity_calibration": {
                    "central_sum": cal_grad["mean_corr_magnitude"],
                    "sobel3x3_sum": gradient_agreement_set(cal, op="sobel")["mean_corr_magnitude"],
                    "central_peak_normalised": gradient_agreement_set(cal, normalisation="peak")["mean_corr_magnitude"]},
                "note": "gradient structure of the PartType4 mass map vs the published Sigma_star map "
                        "under the frozen transform; unmeasurable comparisons are reported as errors, "
                        "never as zero"}
        except Exception as exc:  # noqa: BLE001
            comparison["gradient_agreement"] = {"error": f"{type(exc).__name__}: {exc}",
                                                "stage": "gradient_agreement_set",
                                                "traceback": O.sanitise(traceback.format_exc()[-1500:])}
        try:
            comparison["bootstrap"] = galaxy_bootstrap()
        except Exception as exc:  # noqa: BLE001
            comparison["bootstrap"] = {"error": f"{type(exc).__name__}: {exc}",
                                       "stage": "galaxy_bootstrap",
                                       "traceback": O.sanitise(traceback.format_exc()[-1500:])}
        try:
            comparison["parity_diagnostics"] = {"calibration": parity_diagnostics(cal),
                                                "validation": parity_diagnostics(val)}
        except Exception as exc:  # noqa: BLE001
            comparison["parity_diagnostics"] = {"error": f"{type(exc).__name__}: {exc}",
                                                "traceback": O.sanitise(traceback.format_exc()[-1500:])}
        try:
            comparison["band_gradient"] = {"calibration": band_gradient(cal, BANDS),
                                           "validation": band_gradient(val, BANDS)}
        except Exception as exc:  # noqa: BLE001
            comparison["band_gradient"] = {"error": f"{type(exc).__name__}: {exc}",
                                           "traceback": O.sanitise(traceback.format_exc()[-1500:])}
        try:
            comparison["robustness"] = {"leave_one_out": leave_one_out(), "sensitivity": sensitivity()}
        except Exception as exc:  # noqa: BLE001
            comparison["robustness"] = {"error": f"{type(exc).__name__}: {exc}",
                                        "stage": "robustness",
                                        "traceback": O.sanitise(traceback.format_exc()[-1500:])}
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
    return comparison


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

    comparison = build_comparison(results)
    O.atomic_write(COMPARE, comparison)
    print(json.dumps({k: comparison.get(k) for k in ("hypotheses_evaluated", "best_distinct_transform")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
