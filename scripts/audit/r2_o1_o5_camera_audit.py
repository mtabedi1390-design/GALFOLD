"""Bounded empirical audit of the O1-O5 DR2 camera convention (10 galaxies).

Runs on the frozen split from docs/evidence/r2_camera_audit_split.json:

* calibration galaxies choose ONE global hypothesis (axis order, roll, parity);
* validation galaxies are scored with that frozen hypothesis and never re-fitted.

Method notes that matter for honesty:

* Only SDSS ugriz members for O1-O5 are extracted, straight from the tarball
  stream (no full unpack), so storage stays near the tarball size.
* The mass comparison is a *structural diagnostic*. The projected PartType4 mass
  is rescaled so its second-moment radius matches the image, which makes the
  comparison scale-free by construction; physical scale is reported separately
  and never folded into the hypothesis search.
* O5 is the documented antipode of O4 and is used only as a control.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

import numpy as np  # noqa: E402

from galfold import camera_contract as cc  # noqa: E402
from galfold.cohort import download, product_url  # noqa: E402

BANDS = ("SDSS_u", "SDSS_g", "SDSS_r", "SDSS_i", "SDSS_z")
VIEWS = ("O1", "O2", "O3", "O4", "O5", "FO", "EO")
ROLL_STEPS = 72                     # 5 degree grid: roll is not documented as discrete
AXIS_ORDERS = (("row_z", "col_y"), ("row_y", "col_z"))


# --------------------------------------------------------------------------- #
# acquisition
# --------------------------------------------------------------------------- #
def atlas_members(path: Path) -> List[str]:
    with tarfile.open(path, "r:gz") as tar:
        return [member.name for member in tar.getmembers()]


def wanted_members(names: List[str]) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Select SDSS ugriz for O1-O5 (+FO/EO), dust-attenuated and dust-free."""
    chosen: Dict[str, Dict[str, Dict[str, str]]] = {}
    for name in names:
        base = Path(name).name
        if not base.endswith(".fits"):
            continue
        stem = base[:-5]
        nodust = stem.endswith("_nodust")
        if nodust:
            stem = stem[: -len("_nodust")]
        parts = stem.split("_")
        view = next((part for part in parts if part in VIEWS), None)
        if view is None:
            continue
        band = "_".join(parts[parts.index(view) + 1:])
        if band not in BANDS:
            continue
        chosen.setdefault(view, {}).setdefault(band, {})["nodust" if nodust else "dust"] = name
    return chosen


def read_member(path: Path, name: str) -> Tuple[np.ndarray, str]:
    from astropy.io import fits

    with tarfile.open(path, "r:gz") as tar:
        handle = tar.extractfile(name)
        if handle is None:
            raise RuntimeError(f"cannot extract {name}")
        with fits.open(handle, memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float64)
            bunit = str(hdul[0].header.get("BUNIT", ""))
    return data, bunit


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def moments(image: np.ndarray) -> Dict[str, float]:
    data = np.clip(np.nan_to_num(image, nan=0.0), 0.0, None)
    total = data.sum()
    if total <= 0:
        raise ValueError("empty image")
    yy, xx = np.indices(data.shape, dtype=np.float64)
    cx, cy = (data * xx).sum() / total, (data * yy).sum() / total
    dx, dy = xx - cx, yy - cy
    mxx, myy = (data * dx * dx).sum() / total, (data * dy * dy).sum() / total
    mxy = (data * dx * dy).sum() / total
    theta = 0.5 * math.atan2(2 * mxy, mxx - myy)
    eig = np.linalg.eigvalsh(np.array([[mxx, mxy], [mxy, myy]]))
    return {
        "centroid_x": float(cx), "centroid_y": float(cy),
        "rms_radius": float(math.sqrt(max(eig.sum(), 1e-9))),
        "position_angle_deg": float(math.degrees(theta)),
        "ellipticity": float(1.0 - math.sqrt(max(eig[0], 1e-9) / max(eig[1], 1e-9))),
        "sum": float(total),
    }


def _rescale(image: np.ndarray, shape: int) -> np.ndarray:
    """Bilinear rescale, used only to put two structural maps on one grid."""
    data = np.asarray(image, dtype=np.float64)
    ys = np.linspace(0, data.shape[0] - 1, shape)
    xs = np.linspace(0, data.shape[1] - 1, shape)
    yi, xi = np.meshgrid(ys, xs, indexing="ij")
    y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
    y1 = np.clip(y0 + 1, 0, data.shape[0] - 1)
    x1 = np.clip(x0 + 1, 0, data.shape[1] - 1)
    wy, wx = yi - y0, xi - x0
    return (
        data[y0, x0] * (1 - wy) * (1 - wx) + data[y1, x0] * wy * (1 - wx)
        + data[y0, x1] * (1 - wy) * wx + data[y1, x1] * wy * wx
    )


def project_mass_volume(volume: np.ndarray, los: np.ndarray, roll_deg: float, shape: int = 128) -> np.ndarray:
    """Deposit the 3-D mass cube along ``los`` (orthographic) and rotate in-plane by ``roll``."""
    basis = cc.camera_basis_for_los(los, roll_deg) if hasattr(cc, "camera_basis_for_los") else None
    if basis is None:
        reference = np.array([0.0, 0.0, 1.0]) if abs(los[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
        right = np.cross(reference, los); right /= np.linalg.norm(right)
        up = np.cross(los, right); up /= np.linalg.norm(up)
        angle = math.radians(roll_deg)
        right, up = math.cos(angle) * right + math.sin(angle) * up, -math.sin(angle) * right + math.cos(angle) * up
        basis = np.stack([right, up, los], axis=1)
    size = volume.shape[0]
    axis = np.linspace(-1.0, 1.0, size)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)  # (x, y, z) in cube coords
    coords = points @ basis[:, :2]                                   # project onto (right, up)
    col = ((coords[:, 0] + 1) * 0.5 * (shape - 1)).astype(int).clip(0, shape - 1)
    row = ((1 - (coords[:, 1] + 1) * 0.5) * (shape - 1)).astype(int).clip(0, shape - 1)
    image = np.zeros((shape, shape))
    np.add.at(image, (row, col), volume.ravel())
    return image


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = np.clip(np.nan_to_num(first, nan=0.0), 0.0, None).ravel()
    b = np.clip(np.nan_to_num(second, nan=0.0), 0.0, None).ravel()
    if a.std() <= 0 or b.std() <= 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def structural_compare(mass_proj: np.ndarray, image: np.ndarray, shape: int = 96) -> float:
    """Scale-free structural correlation: both maps rescaled to their own RMS radius."""
    mass_rms = moments(mass_proj)["rms_radius"]
    image_rms = moments(image)["rms_radius"]
    if mass_rms <= 0 or image_rms <= 0:
        return 0.0
    ratio = image_rms / mass_rms
    target = max(int(round(shape * min(ratio, 4.0))), 8)
    return correlation(_rescale(mass_proj, target), _rescale(image, shape))


def analyse(image: np.ndarray, volume: np.ndarray, view: str, roll: float, swap: bool) -> float:
    los = cc.line_of_sight(view)
    projected = project_mass_volume(volume, los, roll)
    if swap:
        projected = projected.T
    return structural_compare(projected, image)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def process_galaxy(sid: int, raw_dir: Path, keep_raw: bool) -> Dict:
    tarball = raw_dir / f"skirt_atlas2_{sid}.tar.gz"
    tarball.parent.mkdir(parents=True, exist_ok=True)
    record = download(product_url(sid, "atlas"), tarball)
    digest = hashlib.sha256()
    with tarball.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    names = atlas_members(tarball)
    chosen = wanted_members(names)
    images: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    bunits = set()
    for view, bands in chosen.items():
        for band, variants in bands.items():
            for kind, member in variants.items():
                data, bunit = read_member(tarball, member)
                bunits.add(bunit)
                images.setdefault(view, {}).setdefault(band, {})[kind] = data
    record.update({
        "bytes": int(tarball.stat().st_size),
        "sha256": digest.hexdigest(),
        "n_members_total": len(names),
        "n_members_selected": sum(len(v) for view in chosen.values() for v in view.values()),
        "views_found": sorted(images),
        "member_names": {view: {band: dict(variants) for band, variants in bands.items()}
                         for view, bands in chosen.items()},
        "bunits": sorted(bunits),
        "shape_sample": [int(v) for v in next(iter(next(iter(images.values())).values()))["dust"].shape],
    })
    if not keep_raw:
        tarball.unlink()

    metrics = {}
    for view, bands in images.items():
        per_band = {}
        for band, variants in bands.items():
            if "dust" not in variants:
                continue
            m = moments(variants["dust"])
            entry = {"dust": m}
            if "nodust" in variants:
                entry["nodust"] = moments(variants["nodust"])
                entry["attenuation_ratio"] = float(
                    variants["dust"].sum() / max(variants["nodust"].sum(), 1e-30)
                )
            per_band[band] = entry
        metrics[view] = per_band
    # Antipodal control: O5 is the documented antipode of O4, so the pair must
    # resemble each other more than any other pair of views does.
    control = {}
    reference = images.get("O4", {}).get("SDSS_r", {}).get("dust")
    partner = images.get("O5", {}).get("SDSS_r", {}).get("dust")
    if reference is not None and partner is not None:
        antipodal = correlation(reference, partner)
        others = [correlation(reference, images[v]["SDSS_r"]["dust"])
                  for v in ("O1", "O2", "O3") if images.get(v, {}).get("SDSS_r", {}).get("dust") is not None]
        control = {"o4_o5_correlation": antipodal, "max_other_view_correlation": max(others) if others else None,
                   "o4_o5_resembles_more": bool(others and antipodal > max(others))}
    return {"subhalo_id": int(sid), "download": record, "metrics": metrics, "images": images, "control": control}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="docs/evidence/r2_camera_audit_split.json")
    parser.add_argument("--cache-dir", required=True, help="dir with <sid>.npz PartType4 caches")
    parser.add_argument("--out", default="docs/evidence/r2_camera_audit")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args(argv)

    split = json.loads(( _REPO / args.split).read_text())
    ids = list(split["calibration_ids"]) + list(split["validation_ids"])
    mine = [sid for index, sid in enumerate(ids) if index % args.shards == args.shard]
    out = _REPO / args.out
    (out / "parts").mkdir(parents=True, exist_ok=True)
    raw = Path(args.cache_dir).parent / "raw_audit"

    results = []
    for sid in mine:
        cache = np.load(Path(args.cache_dir) / f"{sid}.npz")
        volume = cache["volume"].astype(np.float64)
        print(f"[{sid}] downloading atlas ...", flush=True)
        payload = process_galaxy(sid, raw, args.keep_raw)
        images = payload.pop("images")
        # Hypothesis scores per view/band, on calibration separately from validation.
        scores = {}
        for view, bands in images.items():
            if view == "O5":
                continue  # control only
            rgb = bands.get("SDSS_r", {}).get("dust")
            mass = np.clip(volume, 0, None)
            if rgb is None:
                continue
            grid = {}
            for swap in (False, True):
                for step in range(ROLL_STEPS):
                    roll = step * (360.0 / ROLL_STEPS)
                    grid[f"swap={int(swap)}|roll={roll:.0f}"] = analyse(rgb, mass, view, roll, swap)
            scores[view] = grid
        payload["scores"] = scores
        payload["n_particles"] = int(cache["volume"].size)
        results.append(payload)
        (out / "parts" / f"{sid}.json").write_text(json.dumps(payload, indent=2, default=float))
        print(f"[{sid}] done", flush=True)
    combined = out / "parts" / f"shard_{args.shard}.json"
    combined.write_text(json.dumps({"shard": args.shard, "galaxies": results}, default=float))
    print(f"wrote {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
