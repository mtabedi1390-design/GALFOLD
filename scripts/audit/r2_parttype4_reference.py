"""Stage-3 PartType4 reference projections for the frozen ten galaxies.

Primary geometric ground truth is the TNG cutout API, not any cached volume.
For each galaxy: fetch SubhaloPos + catalogue metadata, request a PartType4-only
cutout (Coordinates, Masses), convert units from the file's own attributes,
then project masses onto an 800x800 grid of 100 pc pixels spanning 80 kpc for
each documented direction O1-O5.

The spatial origin is the subhalo position from the catalogue; no per-galaxy
recentring, rotation or oracle transform is applied. Mass conservation is
measured explicitly and out-of-field mass is recorded.
"""
from __future__ import annotations
import hashlib, json, math, sys, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import API, RUN, SNAPSHOT, download

OUT = _REPO / "docs/evidence/r2_camera_audit/stage3_reference_manifest.json"
CALIBRATION = [208816, 601997, 544697, 208818, 582137, 184935]
VALIDATION = [63891, 63871, 418335, 610988]
N_PIX, PIXEL_KPC, FOV_KPC = 800, 0.1, 80.0
ROLL_DEG = (0.0,)  # roll is unresolved; the reference basis is recorded, not fitted
LOS = {"O1": (0.1478, -0.8558, -0.4958), "O2": (-0.9299, 0.3330, 0.1564),
       "O3": (0.7820, 0.5227, 0.3394), "O4": (0.0361, 0.5056, -0.8620)}
LOS["O5"] = tuple(-c for c in LOS["O4"])


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def basis(los):
    n = np.array(los, dtype=float); n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    matrix = np.vstack([u, v, n])
    return matrix, float(np.linalg.det(matrix)), u, v, n


def fetch_json(url: str) -> tuple[dict | None, int]:
    key = __import__("os").environ.get("TNG_API_KEY", "")
    request = urllib.request.Request(url, headers={"api-key": key})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode()), response.status
    except urllib.error.HTTPError as exc:
        return None, exc.code


def project(pos, mass, origin, los, npix=N_PIX, pixel=PIXEL_KPC, fov=FOV_KPC):
    matrix, det, u, v, n = basis(los)
    rel = pos - origin
    along = rel @ n
    px = (rel @ u) / pixel + npix / 2.0
    py = (rel @ v) / pixel + npix / 2.0
    inside = (px >= 0) & (px < npix) & (py >= 0) & (py < npix) & (np.abs(along) <= fov / 2)
    grid = np.zeros((npix, npix), dtype=np.float64)
    if inside.any():
        np.add.at(grid, (py[inside].astype(int), px[inside].astype(int)), mass[inside])
    area_kpc2 = pixel ** 2
    return {"grid": grid / area_kpc2, "matrix": matrix, "det": det, "u": u, "v": v, "n": n,
            "n_inside": int(inside.sum()), "mass_inside": float(mass[inside].sum()),
            "depth_kpc": fov}


def block_mean(grid: np.ndarray, factor: int) -> np.ndarray:
    n = grid.shape[0] // factor * factor
    return grid[:n, :n].reshape(n // factor, factor, n // factor, factor).sum(axis=(1, 3))


def probe(sid: int, role: str, work: Path) -> dict:
    rec: dict = {"subhalo": sid, "role": role}
    started = time.time()
    meta, status = fetch_json(f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/")
    rec["catalogue_status"] = status
    if not meta:
        rec["error"] = f"catalogue HTTP {status}"; return rec
    rec["catalogue_keys"] = sorted(meta)[:40]
    rec["catalogue_keys_full"] = sorted(meta)
    if all(k in meta for k in ("pos_x", "pos_y", "pos_z")):
        pos_key, origin_kind = "pos_xyz", "SubhaloPos (potential minimum)"
        origin_sim = np.array([meta["pos_x"], meta["pos_y"], meta["pos_z"]], dtype=float)
    elif "pos" in meta:
        pos_key, origin_kind = "pos", "SubhaloPos (potential minimum)"
        origin_sim = np.array(meta["pos"], dtype=float)
    elif all(k in meta for k in ("cm_x", "cm_y", "cm_z")):
        pos_key, origin_kind = "cm_xyz", "stellar centre of mass"
        origin_sim = np.array([meta["cm_x"], meta["cm_y"], meta["cm_z"]], dtype=float)
    else:
        rec["error"] = f"no usable position field; keys={sorted(meta)}"; return rec
    rec["origin_kind"] = origin_kind
    rec["centring_status"] = ("subhalo_position" if origin_kind.startswith("SubhaloPos")
                              else "unresolved: only centre-of-mass available, which is not the "
                                   "authoritative DR2 image centre")
    rec["catalogue"] = {"pos_ckpch": origin_sim.tolist(), "origin_kind": pos_key, "mass_stars": meta.get("mass_stars"),
                        "mass_type": meta.get("mass_type"), "npart": meta.get("num_particles"),
                        "units": "SubhaloPos in ckpc/h comoving; Masses in 1e10 Msun/h"}
    cutout = work / f"cutout_{sid}.hdf5"
    urls = [f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/cutout.hdf5"
            f"?stars=PartType4:Coordinates,PartType4:Masses",
            f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/cutout.hdf5?types=4"]
    last = None
    for url in urls:
        try:
            record = download(url, cutout, retries=2, timeout=1800)
            rec["cutout"] = {"url_kind": url.split("?")[1][:40], "bytes": record.get("bytes"),
                             "sha256": record.get("sha256"), "status": record.get("status")}
            break
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
    if "cutout" not in rec:
        rec["error"] = f"cutout failed: {last}"; return rec

    import h5py
    with h5py.File(cutout, "r") as handle:
        part = handle["PartType4"]
        pos = np.asarray(part["Coordinates"], dtype=np.float64)
        mass = np.asarray(part["Masses"], dtype=np.float64)
        attrs = {}
        for key in ("Mass_Unit", "Position_Unit", "HubbleParam", "Time", "Redshift", "Omega0", "OmegaLambda"):
            for source in (handle, handle["Header"], part["Coordinates"], part["Masses"]):
                try:
                    if key in source.attrs:
                        value = source.attrs[key]
                        attrs[key] = float(value) if np.ndim(value) == 0 else str(value)
                        break
                except Exception:  # noqa: BLE001
                    continue
    hubble = float(attrs.get("HubbleParam", 0.6774))
    scale = float(attrs.get("Time", 1.0))          # a = Time in these files
    mass_unit = float(attrs.get("Mass_Unit", 1e10))
    rec["units"] = {"hubble": hubble, "scale_factor": scale, "mass_unit_msun": mass_unit,
                    "attrib": {k: v for k, v in attrs.items()},
                    "conversion": "coords_ckpch_comoving * a / h -> physical kpc; masses * mass_unit / h -> Msun"}
    pos_kpc = pos / hubble * scale
    mass_msun = mass * mass_unit / hubble
    origin_kpc = origin_sim / hubble * scale
    rec["particles"] = {"n": int(pos.shape[0]), "total_mass_msun": float(mass_msun.sum()),
                        "origin_kpc": origin_kpc.tolist()}
    radius = np.linalg.norm(pos_kpc - origin_kpc, axis=1)
    rec["radial_kpc"] = {q: float(np.percentile(radius, q)) for q in (50, 90, 99)} if pos.size else {}

    views: dict = {}
    for view, los in LOS.items():
        result = project(pos_kpc, mass_msun, origin_kpc, los)
        total = float(mass_msun.sum()) or 1.0
        down = block_mean(result["grid"], 10)  # 800 -> 80 px, mass-conserving
        views[view] = {
            "n_particles_inside": result["n_inside"],
            "mass_inside_msun": result["mass_inside"],
            "mass_fraction_inside": round(result["mass_inside"] / total, 6),
            "mass_outside_msun": round(total - result["mass_inside"], 6),
            "projection_matrix": np.round(result["matrix"], 8).tolist(),
            "determinant": round(result["det"], 8),
            "los_unit": [round(float(c), 6) for c in los],
            "image_basis_u": np.round(result["u"], 6).tolist(),
            "image_basis_v": np.round(result["v"], 6).tolist(),
            "depth_kpc": result["depth_kpc"],
            "surface_density_units": "Msun/kpc^2",
            "sum_check_msun": float(result["grid"].sum() * PIXEL_KPC ** 2),
            "downsampled_shape": list(down.shape),
            "map_sha256_80": sha256_bytes(np.round(down, 3).tobytes()),
            "map_peak": float(result["grid"].max()), "map_mean": float(result["grid"].mean()),
        }
        np.savez_compressed(work / f"ref_{sid}_{view}.npz", grid=down.astype(np.float32),
                            matrix=result["matrix"], pixel_kpc=PIXEL_KPC)
        views[view]["npz_sha256"] = sha256_bytes((work / f"ref_{sid}_{view}.npz").read_bytes())
    rec["views"] = views
    rec["conservation"] = {"total_msun": float(mass_msun.sum()),
                           "max_error": max(abs(v["sum_check_msun"] - v["mass_inside_msun"])
                                            / (v["mass_inside_msun"] or 1) for v in views.values())}
    rec["timing_s"] = round(time.time() - started, 1)
    cutout.unlink(missing_ok=True)
    return rec


def main() -> int:
    manifest: dict = {"schema": "galfold.r2_stage3_reference/v1", "stage": 3,
                      "ground_truth": "TNG cutout API PartType4 Coordinates+Masses",
                      "grid": {"n_pix": N_PIX, "pixel_kpc": PIXEL_KPC, "fov_kpc": FOV_KPC},
                      "origin_convention": "SubhaloPos from the catalogue (no recentring)",
                      "roll_deg": list(ROLL_DEG), "calibration": CALIBRATION,
                      "validation": VALIDATION, "galaxies": []}
    work = Path("/tmp/r2s3"); work.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    for sid in CALIBRATION + VALIDATION:
        role = "calibration" if sid in CALIBRATION else "validation"
        print(f"[{role}] {sid}: cutout", flush=True)
        try:
            rec = probe(sid, role, work)
        except Exception as exc:  # noqa: BLE001 - one galaxy must not kill the run
            import traceback
            rec = {"subhalo": sid, "role": role,
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()[-1500:]}
        manifest["galaxies"].append(rec)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(manifest, indent=2) + "\n")
        ok = "views" in rec
        print(f"[{role}] {sid}: {'ok' if ok else 'FAILED ' + str(rec.get('error'))[:90]}", flush=True)
    done = [g for g in manifest["galaxies"] if "views" in g]
    manifest["status"] = {"galaxies_ok": len(done), "galaxies_total": len(manifest["galaxies"]),
                          "all_conserved": all(g["conservation"]["max_error"] < 1e-9 for g in done) if done else None,
                          "o4_o5_antipodal_det": all(
                              abs(g["views"]["O4"]["determinant"] + 1.0) < 1e-6 and
                              abs(g["views"]["O5"]["determinant"] + 1.0) < 1e-6 for g in done) if done else None}
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["status"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
