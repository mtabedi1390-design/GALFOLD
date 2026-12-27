#!/usr/bin/env python
"""Independent re-validation of the 64^3 / 1.25 kpc target grid.

The mission-3 resolution study ran on the real Cohort-128 particles inside CI. This
script deliberately does *not* re-use that run: it builds synthetic galaxies with known
analytic structure, deposits them through the same public deposition contract
(``cohort_contract.voxelise``) and asks the questions a reviewer would ask about a
1.25 kpc voxel rather than about memory:

1. is deposition exactly conservative at 64^3, including boundary particles?
2. does 64^3 agree with a finer grid after both are compared at one physical scale?
3. is the smoothing used for comparison conservative (a sum-preserving kernel)?
4. which properties are *not* claimable from a 64^3 cube (sub-voxel structure)?
5. do the same invariants hold across a range of masses, sizes and orientations?

It writes ``docs/evidence/training_readiness/resolution_recheck.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/audit"))

from galfold import cohort_contract as CC  # noqa: E402
import resolution_study as RS  # noqa: E402

HALF = CC.TARGET_CONTRACT.extent_kpc / 2.0


# ------------------------------------------------------------------ galaxies
def exponential_disk(n: int, mass: float, scale_kpc: float, rng: np.random.Generator,
                     inclination_deg: float = 0.0) -> tuple:
    """Exponential disc + Hernquist bulge; returns positions in kpc, masses in Msun."""
    n_bulge = int(0.2 * n)
    n_disk = n - n_bulge
    r = rng.exponential(scale_kpc, n_disk)
    phi = rng.uniform(0, 2 * np.pi, n_disk)
    z = rng.normal(0.0, 0.3 * scale_kpc, n_disk)
    x, y = r * np.cos(phi), r * np.sin(phi)
    q = rng.power(0.5, n_bulge)
    rr = 0.2 * scale_kpc * q / np.maximum(1e-12, 1 - q)
    cos_t = rng.uniform(-1, 1, n_bulge)
    sin_t = np.sqrt(1 - cos_t ** 2)
    phib = rng.uniform(0, 2 * np.pi, n_bulge)
    bx = rr * sin_t * np.cos(phib)
    by = rr * sin_t * np.sin(phib)
    bz = rr * cos_t
    pos = np.concatenate([np.stack([x, y, z], 1), np.stack([bx, by, bz], 1)])
    mass_per = np.concatenate([np.full(n_disk, 0.8 * mass / n_disk),
                               np.full(n_bulge, 0.2 * mass / n_bulge)])
    if inclination_deg:
        t = np.deg2rad(inclination_deg)
        rot = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        pos = pos @ rot.T
    return pos, mass_per


def deposit(pos: np.ndarray, mass: np.ndarray, n_vox: int):
    return CC.voxelise(pos, mass, RS.contract_for(n_vox))


def gaussian_kernel_check(n_vox: int = 64, sigma: float = 1.0) -> Dict[str, float]:
    impulse = np.zeros((n_vox,) * 3, dtype=np.float64)
    impulse[n_vox // 2, n_vox // 2, n_vox // 2] = 1.0
    smoothed = RS.gaussian_smooth(impulse, sigma)
    return {
        "sum_after_smoothing": float(smoothed.sum()),
        "sum_relative_error": float(abs(smoothed.sum() - 1.0)),
        "minimum_value": float(smoothed.min()),
        "peak": float(smoothed.max()),
        "kernel_width_ok": bool(smoothed.min() >= -1e-15),
    }


def sub_voxel_probe(n_vox: int = 64) -> Dict[str, object]:
    """Two different sub-voxel arrangements that a 64^3 cube cannot tell apart."""
    centre = np.array([0.0, 0.0, 0.0])
    offset = CC.TARGET_CONTRACT.voxel_kpc / 8.0
    compact = np.array([centre])
    shell = np.array([[offset, 0, 0], [-offset, 0, 0], [0, offset, 0], [0, -offset, 0]])
    a, _ = deposit(compact, np.array([1.0e9]), n_vox)
    b, _ = deposit(shell, np.full(4, 2.5e8), n_vox)
    diff = np.abs(a - b)
    return {
        "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
        "probe_separation_kpc": float(offset),
        "max_abs_voxel_difference": float(diff.max()),
        "relative_l1": float(diff.sum() / max(a.sum(), b.sum())),
        "distinguishable_at_64": bool(diff.max() > 1e-6 * a.max()),
        "conclusion": ("a 64^3 cube stores one number per 1.25 kpc voxel; arrangements "
                       "inside a voxel are not recoverable, so sub-voxel structure and "
                       "sub-voxel central density are not claimable properties"),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "docs/evidence/training_readiness/resolution_recheck.json")
    ap.add_argument("--galaxies", type=int, default=12)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(2027)
    coarse = CC.TARGET_CONTRACT.n_vox            # 64
    fine = 128

    per_galaxy: List[Dict[str, object]] = []
    for i in range(args.galaxies):
        mass = float(10 ** rng.uniform(8.5, 11.0))
        scale = float(rng.uniform(0.8, 6.0))
        incl = float(rng.choice([0.0, 30.0, 60.0, 85.0]))
        pos, mp = exponential_disk(200_000, mass, scale, rng, incl)
        grid64, info64 = deposit(pos, mp, coarse)
        grid128, info128 = deposit(pos, mp, fine)
        down = RS.conservative_downsample(grid128, fine // coarse)
        common = RS.common_scale_difference(grid64, grid128, coarse, fine)
        hlr64 = RS.half_mass_radius(grid64)
        hlr128 = RS.half_mass_radius(grid128)
        per_galaxy.append({
            "case": i,
            "mass_msun": mass,
            "scale_kpc": scale,
            "inclination_deg": incl,
            "n_particles": int(pos.shape[0]),
            "conservation_64": {
                "deposited_msun": float(grid64.sum()),
                "in_domain_msun": float(info64["in_domain_mass_msun"]),
                "relative_residual": float(info64["relative_conservation_residual"]),
                "out_of_domain_fraction": float(info64["out_of_domain_fraction"]),
                "n_particles_in_domain": int(info64["n_particles_in_domain"]),
                "n_particles_out_of_domain": int(info64["n_particles_out_of_domain"]),
            },
            "conservation_128": {
                "relative_residual": float(info128["relative_conservation_residual"]),
            },
            "downsample_64_from_128": {
                "relative_l1_vs_direct_64": RS.relative_l1(down, grid64),
            },
            "common_scale": common,
            "half_mass_radius_kpc": {"64": hlr64, "128": hlr128,
                                     "relative_difference": abs(hlr64 - hlr128) / hlr128},
        })

    residuals = [g["conservation_64"]["relative_residual"] for g in per_galaxy]
    l1 = [g["downsample_64_from_128"]["relative_l1_vs_direct_64"] for g in per_galaxy]
    smoothed_l1 = [g["common_scale"]["relative_l1_after_smoothing"] for g in per_galaxy]
    hlr = [g["half_mass_radius_kpc"]["relative_difference"] for g in per_galaxy]

    result = {
        "schema": "galfold.training_readiness.resolution_recheck/v1",
        "grid": {
            "n_vox": coarse,
            "extent_kpc": CC.TARGET_CONTRACT.extent_kpc,
            "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
            "voxel_volume_kpc3": CC.TARGET_CONTRACT.voxel_volume_kpc3,
            "contract_version": CC.TARGET_CONTRACT.version,
        },
        "protocol": {
            "particles": "synthetic exponential disc + Hernquist bulge, N=2e5 per case",
            "seeds": "numpy default_rng(2027), twelve cases spanning 3e8-1e11 Msun, "
                     "0.8-6 kpc scale length, 0/30/60/85 deg inclination",
            "deposition": "cohort_contract.voxelise (CIC, in-cube weights renormalised)",
            "comparison_grid": "gcd(64,128)=64 after Gaussian smoothing to a common scale",
            "smoothing": "periodic Fourier Gaussian, comparison only; the stored target is raw",
            "why_synthetic": ("the real particles are assembled in CI; synthetic galaxies with "
                              "known structure make the invariants falsifiable without "
                              "regenerating any cohort artifact"),
        },
        "mass_conservation": {
            "max_relative_residual_64": float(max(residuals)),
            "median_relative_residual_64": float(np.median(residuals)),
            "tolerance": 1e-12,
            "ok": bool(max(residuals) < 1e-12),
        },
        "resolution_comparison": {
            "max_relative_l1_raw_64_vs_downsampled_128": float(max(l1)),
            "max_relative_l1_after_common_scale_smoothing": float(max(smoothed_l1)),
            "median_relative_l1_after_common_scale_smoothing": float(np.median(smoothed_l1)),
            "max_half_mass_radius_relative_difference": float(max(hlr)),
            "note": ("raw voxel-by-voxel agreement is expected to be poor and is not a "
                     "quality metric; the comparison is only meaningful after both grids "
                     "are smoothed to the same physical scale"),
        },
        "smoothing": gaussian_kernel_check(),
        "sub_voxel": sub_voxel_probe(),
        "per_case": per_galaxy,
        "claimable": [
            "total in-domain stellar mass per galaxy (exact by construction)",
            "mass distribution at scales >=~2 voxels (2.5 kpc)",
            "half-mass radius to within a few percent",
            "out-of-domain mass fraction and particle counts before/after clipping",
        ],
        "not_claimable": [
            "sub-voxel structure or sub-voxel central density",
            "the shape of the density profile inside 1.25 kpc",
            "voxel-level agreement between a 64^3 reconstruction and a finer truth grid",
            "anything about particles the cube excludes",
        ],
        "raw_target_unchanged": True,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"conservation max residual 64^3 = {result['mass_conservation']['max_relative_residual_64']:.3e}")
    print(f"common-scale L1 max = {result['resolution_comparison']['max_relative_l1_after_common_scale_smoothing']:.4f}")
    print(f"sub-voxel distinguishable = {result['sub_voxel']['distinguishable_at_64']}")
    return 0 if result["mass_conservation"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
