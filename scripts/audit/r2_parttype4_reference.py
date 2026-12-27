"""Stage-3 PartType4 reference projections via the authoritative cutout contract.

Per subhalo: read the catalogue JSON, use ``cutouts.subhalo`` as the cutout URL
(falling back to the derived /cutout.hdf5 endpoint, never the parent-halo
cutout), and request ``{"stars": "Coordinates,Masses"}`` with the api-key
header. HTTP error bodies are preserved rather than discarded.

Units follow the documented TNG convention: coordinates are ckpc/h comoving,
converted with a/h; masses are 1e10 Msun/h, converted with 1/h. The origin is
SubhaloPos (pos_x/pos_y/pos_z) with periodic wrapping; nothing is recentred or
rotated per galaxy.
"""
from __future__ import annotations
import hashlib, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import API, RUN, SNAPSHOT

OUT = _REPO / "docs/evidence/r2_camera_audit/stage3_reference_manifest.json"
FIRST, REST = 208816, [601997, 544697, 208818, 582137, 184935, 63891, 63871, 418335, 610988]
CALIBRATION = [208816, 601997, 544697, 208818, 582137, 184935]
N_PIX, PIXEL_KPC, FOV_KPC = 800, 0.1, 80.0
LOS = {"O1": (0.1478, -0.8558, -0.4958), "O2": (-0.9299, 0.3330, 0.1564),
       "O3": (0.7820, 0.5227, 0.3394), "O4": (0.0361, 0.5056, -0.8620)}
LOS["O5"] = tuple(-c for c in LOS["O4"])


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_json(url: str) -> tuple[dict | None, int, str]:
    key = os.environ.get("TNG_API_KEY", "")
    request = urllib.request.Request(url, headers={"api-key": key})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode()), response.status, ""
    except urllib.error.HTTPError as exc:
        return None, exc.code, exc.read(600).decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return None, 0, f"{type(exc).__name__}: {exc}"


def download_cutout(url: str, dest: Path) -> dict:
    key = os.environ.get("TNG_API_KEY", "")
    sep = "&" if "?" in url else "?"
    full = f"{url}{sep}{urllib.parse.urlencode({'stars': 'Coordinates,Masses'})}"
    started = time.time()
    request = urllib.request.Request(full, headers={"api-key": key})
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            status = response.status
            ctype = response.headers.get("Content-Type", "")
            digest, total = hashlib.sha256(), 0
            with dest.open("wb") as handle:
                for block in iter(lambda: response.read(1 << 22), b""):
                    digest.update(block); handle.write(block); total += len(block)
            return {"status": status, "content_type": ctype, "bytes": total,
                    "sha256": digest.hexdigest(), "duration_s": round(time.time() - started, 1),
                    "request": "stars=Coordinates,Masses", "url_query": "stars=Coordinates,Masses"}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error_body": exc.read(1200).decode("utf-8", "replace"),
                "content_type": exc.headers.get("Content-Type", ""),
                "duration_s": round(time.time() - started, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"status": None, "error": f"{type(exc).__name__}: {exc}",
                "duration_s": round(time.time() - started, 1)}


def basis(los):
    n = np.array(los, float); n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return np.vstack([u, v, n]), float(np.linalg.det(np.vstack([u, v, n]))), u, v, n


def project(rel, mass, los):
    matrix, det, u, v, n = basis(los)
    px = (rel @ u) / PIXEL_KPC + N_PIX / 2.0
    py = (rel @ v) / PIXEL_KPC + N_PIX / 2.0
    inside = (px >= 0) & (px < N_PIX) & (py >= 0) & (py < N_PIX)
    grid = np.zeros((N_PIX, N_PIX))
    if inside.any():
        np.add.at(grid, (py[inside].astype(int), px[inside].astype(int)), mass[inside])
    grid /= PIXEL_KPC ** 2
    down = grid.reshape(N_PIX // 10, 10, N_PIX // 10, 10).sum(axis=(1, 3))
    return {"n_inside": int(inside.sum()), "mass_inside": float(mass[inside].sum()),
            "grid": grid, "down": down, "matrix": matrix, "det": det,
            "u": u, "v": v, "los": list(los)}


def probe(sid: int, work: Path) -> dict:
    rec: dict = {"subhalo": sid, "role": "calibration" if sid in CALIBRATION else "validation"}
    meta, status, err = fetch_json(f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/")
    rec["catalogue_status"] = status
    if not meta:
        rec["error"] = f"catalogue HTTP {status}: {err[:200]}"; return rec
    cutouts = meta.get("cutouts") or {}
    url = cutouts.get("subhalo")
    rec["cutout_source"] = "catalogue.cutouts.subhalo" if url else "derived /cutout.hdf5"
    if not url:
        url = meta.get("cutout_url") or f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/cutout.hdf5"
    if url.startswith("/"):
        url = "https://www.tng-project.org" + url
    rec["cutout_url"] = url.rsplit("/api", 1)[0] + url[url.find("/api"):] if "/api" in url else url
    rec["cutout_url"] = rec["cutout_url"].split("?")[0]

    dest = work / f"cut_{sid}.hdf5"
    dl = download_cutout(url, dest)
    rec["cutout"] = dl
    if dl.get("status") != 200 or not dest.exists():
        rec["error"] = f"cutout HTTP {dl.get('status')}"; return rec

    import h5py
    with h5py.File(dest, "r") as handle:
        if "PartType4" not in handle:
            rec["error"] = f"no PartType4 group; top-level={list(handle)}"; return rec
        part = handle["PartType4"]
        rec["hdf5_keys"] = sorted(part)
        if "Coordinates" not in part or "Masses" not in part:
            rec["error"] = f"missing datasets; have {sorted(part)}"; return rec
        pos = np.asarray(part["Coordinates"], float)
        mass = np.asarray(part["Masses"], float)
        attrs: dict = {}
        for scope in (handle["Header"] if "Header" in handle else handle, part):
            for key in scope.attrs:
                try:
                    value = scope.attrs[key]
                    attrs.setdefault(key, float(value) if np.ndim(value) == 0 else str(value))
                except Exception:  # noqa: BLE001
                    continue
    hubble = float(attrs.get("HubbleParam", 0.6774))
    scale = float(attrs.get("Time", 1.0 / (1.0 + float(attrs.get("Redshift", 0.0)))))
    box_ckpch = float(attrs.get("BoxSize", 0.0))
    mass_unit = float(attrs.get("Mass_Unit", 1e10))
    origin = np.array([meta["pos_x"], meta["pos_y"], meta["pos_z"]], float)
    pos_kpc, origin_kpc = pos / hubble * scale, origin / hubble * scale
    mass_msun = mass * mass_unit / hubble

    rel = pos_kpc - origin_kpc
    box_kpc = box_ckpch / hubble * scale
    wrapped = 0
    if box_kpc > 0:
        rel, wrapped = rel - box_kpc * np.round(rel / box_kpc), int(np.any(np.abs(rel - (pos_kpc - origin_kpc)) > 0))

    ncoord, nmass = pos.shape, mass.shape
    checks = {
        "status_200": dl.get("status") == 200,
        "coordinates_n_by_3": ncoord[0] == nmass[0] and ncoord[1] == 3,
        "masses_1d": mass.ndim == 1,
        "counts_agree": pos.shape[0] == mass.shape[0] and pos.shape[0] > 0,
        "finite": bool(np.isfinite(pos).all() and np.isfinite(mass).all()),
        "mass_positive": bool((mass > 0).all()),
    }
    total = float(mass_msun.sum())
    cat_mass = float(meta.get("mass_stars", 0.0)) * 1e10
    checks["mass_consistent_with_catalogue"] = bool(
        cat_mass > 0 and 0.5 < (total / cat_mass) < 2.0)
    rec.update({"particles": {"n": int(pos.shape[0]), "coordinates_shape": list(ncoord),
                              "masses_shape": list(nmass), "total_mass_msun": total,
                              "catalogue_mass_stars_msun": cat_mass,
                              "mass_ratio_to_catalogue": round(total / cat_mass, 4) if cat_mass else None},
                "units": {"hubble": hubble, "scale_factor": scale, "mass_unit_msun": mass_unit,
                          "box_kpc": box_kpc, "periodic_wrap_applied": wrapped,
                          "attrib_keys": sorted(attrs)[:20]},
                "origin": {"kind": "SubhaloPos", "kpc": origin_kpc.tolist()},
                "checks": checks, "gate_passed": all(checks.values())})
    radius = np.linalg.norm(rel, axis=1)
    rec["radial_kpc"] = {q: round(float(np.percentile(radius, q)), 2) for q in (50, 90, 99)}

    views = {}
    for view, los in LOS.items():
        result = project(rel, mass_msun, los)
        npz = work / f"ref_{sid}_{view}.npz"
        np.savez_compressed(npz, grid=result["down"].astype(np.float32),
                            matrix=result["matrix"], pixel_kpc=PIXEL_KPC)
        views[view] = {
            "n_inside": result["n_inside"], "mass_inside_msun": result["mass_inside"],
            "mass_fraction_inside": round(result["mass_inside"] / (total or 1.0), 6),
            "mass_outside_msun": round(total - result["mass_inside"], 6),
            "conservation_error": abs(result["grid"].sum() * PIXEL_KPC ** 2 - result["mass_inside"]) / (result["mass_inside"] or 1.0),
            "projection_matrix": np.round(result["matrix"], 8).tolist(), "determinant": round(result["det"], 8),
            "los_unit": [round(c, 6) for c in los],
            "image_basis_u": np.round(result["u"], 6).tolist(), "image_basis_v": np.round(result["v"], 6).tolist(),
            "surface_density_units": "Msun/kpc^2", "downsampled_shape": list(result["down"].shape),
            "npz_sha256": sha256_bytes(npz.read_bytes()),
            "map_peak": float(result["grid"].max()), "map_mean": float(result["grid"].mean())}
    rec["views"] = views
    dest.unlink(missing_ok=True)
    return rec


def main() -> int:
    manifest: dict = {"schema": "galfold.r2_stage3_reference/v2", "stage": 3,
                      "ground_truth": "TNG cutout API: cutouts.subhalo + stars=Coordinates,Masses",
                      "grid": {"n_pix": N_PIX, "pixel_kpc": PIXEL_KPC, "fov_kpc": FOV_KPC},
                      "units": "coords ckpc/h comoving -> kpc via a/h; masses 1e10 Msun/h -> 1/h",
                      "origin_convention": "SubhaloPos (pos_x,pos_y,pos_z), periodic wrap",
                      "plan": {"first": FIRST, "rest": REST}, "galaxies": []}
    work = Path("/tmp/r2s3"); work.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")

    first = probe(FIRST, work)
    manifest["galaxies"].append(first)
    manifest["single_galaxy_gate"] = {"subhalo": FIRST, "passed": bool(first.get("gate_passed")),
                                      "checks": first.get("checks"), "error": first.get("error"),
                                      "cutout": first.get("cutout")}
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["single_galaxy_gate"], indent=2))
    if not first.get("gate_passed"):
        manifest["status"] = {"stopped": "single-galaxy gate failed", "galaxies_recorded": 1}
        OUT.write_text(json.dumps(manifest, indent=2) + "\n")
        return 0

    for sid in REST:
        try:
            rec = probe(sid, work)
        except Exception as exc:  # noqa: BLE001
            import traceback
            rec = {"subhalo": sid, "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()[-1200:]}
        manifest["galaxies"].append(rec)
        OUT.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{sid}: {'ok' if 'views' in rec else rec.get('error')}", flush=True)
    done = [g for g in manifest["galaxies"] if "views" in g]
    manifest["status"] = {"galaxies_ok": len(done), "galaxies_total": len(manifest["galaxies"]),
                          "all_gates_passed": all(g.get("gate_passed") for g in done) if done else None,
                          "max_conservation_error": max((v["conservation_error"] for g in done for v in g["views"].values()), default=None)}
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["status"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
