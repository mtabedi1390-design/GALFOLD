"""Acquisition and preprocessing of the TNG50-SKIRT Atlas DR2 galaxy cohort.

Scientific design decisions (documented in docs/DATA_ACQUISITION.md):

1. **Cohort selection.** The official DR2 sample catalogue
   (Baes et al. 2024, 1,154 TNG50-1 subhalos at z=0) is filtered to
   1e10 <= M*/Msun < 5e10 (636 galaxies). Rationale:
   - N_star >= ~1.8e5 particles per galaxy -> smooth CIC density fields
     at 32^3 (>= a few particles per voxel on average inside the grid);
   - bounded raw cutout size (<= ~30 MB) per galaxy;
   - >= 512 distinct galaxy identities with margin for transfer failures.
   The excluded 127 galaxies with M* >= 5e10 Msun would each require
   100-400 MB transfers (the full cohort needs ~25 GB and ~10 h); the 259
   galaxies below 1e10 Msun have lower particle numbers (noisier fields).
   Both exclusions are reported honestly as scope limitations.

2. **Data products per galaxy.** Only stellar-particle cutouts
   (PartType4: Coordinates + Masses) are retrieved; the DR2 SKIRT atlas
   image tarballs (~596 MB per galaxy) are NOT retrieved at cohort scale
   (would need ~300+ GB); the mandate's DR2-image input path is therefore
   replaced by particle-derived mass projections and this is documented.

3. **Physical units.** Snapshot coordinates are ckpc/h; masses are
   1e10 Msun/h; h = 0.6774 (TNG50-1 header). At z=0 (a=1):
   x_phys[kpc] = x_value / h; M_phys[Msun] = value * 1e10 / h.
   Cross-checked against the catalogue columns (agreement to <1e-3).

4. **Centering / orientation.** Volumes are centred on the stellar
   mass-weighted mean of the cutout; a deterministic per-subhalo uniform
   SO(3) rotation (seed = subhalo id) randomises the viewing frame, so
   the 3 orthogonal projections are 3 randomly-orientated viewing
   directions, giving orientation diversity across the cohort. The same
   rotation is recorded in the manifest, so projections are reproducible.

5. **Voxelisation.** Trilinear CIC deposition on a 32^3 grid with
   half-extent 5 * R_half (the original GALFOLD CORE convention,
   `galfold.volumes`). Mass accounting (in-grid / out-of-grid / deposited)
   is recorded per galaxy; eps_dep must be ~0 (CIC conserves in-grid mass).

6. **Views.** The three model inputs are the axis sums of the CIC volume
   (x, y, z): intrinsic stellar-mass projections in Msun per pixel,
   exactly consistent with the differentiable forward operator
   `project_volume` used in the projection-consistency loss. No PSF/noise
   is applied to the primary dataset (dust- and noise-free mass
   projections); observation-stage corruption is studied separately in
   the robustness experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise ImportError("h5py is required for cutout processing") from exc

HUBBLE = 0.6774           # TNG50-1 header (verified via API)
MASS_UNIT = 1e10 / HUBBLE  # value -> Msun
LENGTH_UNIT = 1.0 / HUBBLE  # ckpc/h value -> physical kpc at z=0
BOX_CKPC_H = 35000.0       # TNG50-1 box size (API-verified)


def cyclic_center(x: np.ndarray, w: np.ndarray, L: float) -> float:
    """Mass-weighted cyclic mean of an angle-encoded periodic coordinate.

    Handles subhalos that straddle the periodic box boundary: the naive
    arithmetic mean of a wrapped distribution is meaningless, this is not.
    For mid-box (contiguous) distributions it equals the arithmetic mean.
    """
    ang = 2.0 * np.pi * (np.asarray(x, dtype=np.float64) % L) / L
    c = float((w * np.cos(ang)).sum())
    s = float((w * np.sin(ang)).sum())
    theta = np.arctan2(s, c)
    return float((theta / (2.0 * np.pi)) * L % L)


def unwrap_about(coords: np.ndarray, masses: np.ndarray, L: float
                 ) -> np.ndarray:
    """Shift coordinates so the distribution is contiguous about the origin.

    Uses the per-axis cyclic centre, then the mass-weighted mean of the
    unwrapped positions. Mid-box galaxies are unchanged (wrap is identity
    there); edge-straddling subhalos become contiguous.
    """
    rel = np.empty_like(coords)
    for ax in range(3):
        cx = cyclic_center(coords[:, ax], masses, L)
        rel[:, ax] = ((coords[:, ax] - cx + L / 2.0) % L) - L / 2.0
    centre = (rel * masses[:, None]).sum(axis=0) / masses.sum()
    return rel - centre
CATALOGUE_URL = (
    "https://www.tng-project.org/files/data/baes24_tng50_skirt_atlas.txt"
)
API = "https://www.tng-project.org/api"
RUN = "TNG50-1"
SNAPSHOT = 99
SELECT_MSTAR_MIN = 1.0e10  # Msun
SELECT_MSTAR_MAX = 5.0e10  # Msun (exclusive)
N_VOX = 32
HALF_EXTENT_RHALF = 5.0

# Fixed a priori input-feature scale for log1p(I/i0) (power of ten chosen
# from order-of-magnitude physics: Msun-per-pixel surface mass densities of
# 10^10-10^11 Msun galaxies projected onto 32^2 pixels are ~1e6-1e8 Msun).
I0_MSUN_PER_PIXEL = 1.0e6


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_catalogue(text: str) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if not parts[0].isdigit():
            continue
        rows.append({
            "subhalo_id": int(parts[0]),
            "mstar_msun": float(parts[1]),
            "mgas_msun": float(parts[2]),
            "mdm_msun": float(parts[3]),
            "sfr_msun_yr": float(parts[4]),
            "r_half_kpc": float(parts[5]),
        })
    ids = [r["subhalo_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate subhalo ids in catalogue")
    return rows


def select_cohort(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    sel = [r for r in rows
           if SELECT_MSTAR_MIN <= r["mstar_msun"] < SELECT_MSTAR_MAX]
    sel.sort(key=lambda r: r["subhalo_id"])
    return sel


def sample_so3_seeded(subhalo_id: int) -> np.ndarray:
    """Deterministic uniform rotation for this galaxy (quaternion method)."""
    rng = np.random.default_rng(subhalo_id)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def cic_volume(coords: np.ndarray, mass: np.ndarray,
               half_extent: float, n_vox: int) -> tuple:
    """Trilinear CIC deposition (adapted from galfold.volumes.cic_volume)."""
    half = float(half_extent)
    inside = (np.abs(coords) < half).all(axis=1)
    xyz, m = coords[inside], mass[inside]
    voxel = 2.0 * half / n_vox
    g = (xyz + half) / voxel - 0.5
    i0 = np.floor(g).astype(np.int64)
    frac = g - i0
    volume = np.zeros((n_vox, n_vox, n_vox), dtype=np.float64)
    for dx in (0, 1):
        wx = frac[:, 0] if dx else 1.0 - frac[:, 0]
        for dy in (0, 1):
            wy = frac[:, 1] if dy else 1.0 - frac[:, 1]
            for dz in (0, 1):
                wz = frac[:, 2] if dz else 1.0 - frac[:, 2]
                ix = np.clip(i0[:, 0] + dx, 0, n_vox - 1)
                iy = np.clip(i0[:, 1] + dy, 0, n_vox - 1)
                iz = np.clip(i0[:, 2] + dz, 0, n_vox - 1)
                np.add.at(volume, (ix, iy, iz), m * wx * wy * wz)
    acc = {
        "mass_total_msun": float(mass.sum()),
        "mass_in_grid_msun": float(m.sum()),
        "mass_outside_msun": float(mass.sum() - m.sum()),
        "mass_deposited_msun": float(volume.sum()),
        "eps_dep": float((volume.sum() - m.sum()) / m.sum()) if m.sum() else float("nan"),
        "f_retained": float(m.sum() / mass.sum()) if mass.sum() else float("nan"),
        "n_particles": int(len(mass)),
        "n_particles_in": int(inside.sum()),
    }
    return volume, acc


def cutout_url(subhalo_id: int) -> str:
    return (f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{subhalo_id}/"
            f"cutout.hdf5?stars=Coordinates,Masses")


def download_cutout(subhalo_id: int, dest: Path, api_key: str,
                    max_time: int = 900) -> Path:
    """curl with redirect-following (the API 302s to a tokenised data host)."""
    cmd = ["curl", "-sSL", "--retry", "3", "--retry-delay", "5",
           "--max-time", str(max_time), "-H", f"api-key: {api_key}",
           cutout_url(subhalo_id), "-o", str(dest)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"curl exit {proc.returncode}")
    return dest


def process_galaxy(subhalo_id: int, raw_path: Path, row: Dict[str, float],
                   out_dir: Path) -> Dict:
    """Cutout -> centred rotated frame -> CIC 32^3 volume + 3 axis views."""
    with h5py.File(raw_path, "r") as f:
        g = f["PartType4"]
        coords = np.asarray(g["Coordinates"][:], dtype=np.float64)
        masses = np.asarray(g["Masses"][:], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(masses) != len(coords):
        raise ValueError("malformed cutout datasets")
    if len(masses) == 0 or not np.isfinite(coords).all() \
            or not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("empty / non-finite / negative-mass cutout")

    xyz_phys = coords * LENGTH_UNIT            # kpc
    m_msun = masses * MASS_UNIT                # Msun

    # periodic-boundary-safe centring (see unwrap_about): mid-box
    # galaxies get the same result as naive centring; edge-straddlers
    # (e.g. subhalo 167400) are made contiguous instead of split.
    xyz_c = unwrap_about(xyz_phys, m_msun,
                         BOX_CKPC_H * LENGTH_UNIT)
    rot = sample_so3_seeded(subhalo_id)
    xyz_r = xyz_c @ rot                       # camera frame

    r_half = row["r_half_kpc"]
    half_extent = HALF_EXTENT_RHALF * r_half
    volume, acc = cic_volume(xyz_r, m_msun, half_extent, N_VOX)

    # three orthogonal intrinsic mass projections: axis sums of the SAME grid
    views = np.stack([volume.sum(axis=0), volume.sum(axis=1),
                      volume.sum(axis=2)]).astype(np.float32)  # (3, D, D)

    frac = (volume / volume.sum()).astype(np.float32) if volume.sum() > 0 \
        else np.full((N_VOX,) * 3, 1.0 / N_VOX ** 3, np.float32)
    if not np.isfinite(volume).all() or volume.sum() <= 0:
        raise ValueError("non-finite or empty CIC volume")

    m_cut = float(m_msun.sum())
    m_cat = row["mstar_msun"]
    integrity = {
        "mstar_cutout_msun": m_cut,
        "mstar_catalogue_msun": m_cat,
        "rel_mass_diff": abs(m_cut - m_cat) / m_cat,
        "mass_ok": abs(m_cut - m_cat) / m_cat < 0.05,
        "eps_dep_ok": abs(acc["eps_dep"]) < 1e-6,
    }

    out = out_dir / f"gal_{subhalo_id:06d}.npz"
    np.savez_compressed(
        out,
        volume=volume.astype(np.float32),   # Msun per voxel (32^3)
        views=views,                        # Msun per pixel (3, 32, 32)
        rotation=rot.astype(np.float32),
    )
    record = {
        "subhalo_id": subhalo_id,
        "simulation": RUN,
        "snapshot": SNAPSHOT,
        "mstar_msun": m_cat,
        "mgas_msun": row["mgas_msun"],
        "mdm_msun": row["mdm_msun"],
        "sfr_msun_yr": row["sfr_msun_yr"],
        "r_half_kpc": r_half,
        "half_extent_kpc": half_extent,
        "n_vox": N_VOX,
        "voxel_kpc": 2.0 * half_extent / N_VOX,
        "n_star_particles": acc["n_particles"],
        "rotation": rot.tolist(),
        "view_axes": ["x", "y", "z"],
        "mass_accounting": acc,
        "integrity": integrity,
        "npz_path": str(out),
        "npz_sha256": _sha256(out),
        "raw_bytes": int(raw_path.stat().st_size),
        "utc": _now(),
        "data_source": (
            "TNG50-1 snapshot 99 PartType4 cutout (Coordinates, Masses), "
            "tng-project.org API; DR2 sample: Baes et al. 2024 "
            "(arXiv:2401.04204) TNG50-SKIRT Atlas DR2 catalogue"
        ),
        "preprocessing": {
            "center": "stellar mass-weighted mean",
            "orientation": f"per-subhalo deterministic SO(3), seed={subhalo_id}",
            "grid": f"CIC {N_VOX}^3, half-extent {HALF_EXTENT_RHALF} R_half",
            "views": "axis sums of CIC volume, Msun per pixel",
            "units": "Msun; kpc; h=0.6774",
        },
    }
    return record


def _sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
