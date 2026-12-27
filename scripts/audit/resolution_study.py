"""Resolution study for the fixed 80 kpc stellar-mass target.

The question is not "does 64^3 fit in memory" but "which structures the reconstruction must
recover survive at 1.25 kpc voxels". The module therefore compares grids deposited from the
*same particles*, with the *same* deposition and boundary contract, and reports physical
diagnostics rather than pictures.

Contract reused deliberately: deposition goes through
:func:`galfold.cohort_contract.voxelise` with the same 80 kpc extent and the same
conservative boundary rule, so a resolution comparison can never be confounded by a
different domain, a different particle selection or a different deposition kernel.

Conservative downsampling is a block **sum** of voxel masses (never an average of
densities), followed by an explicit conversion with the new voxel volume.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import math

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from galfold import cohort_contract as CC  # noqa: E402

EXTENT_KPC = 80.0
RESOLUTIONS: Tuple[int, ...] = (64, 96, 128)
REFERENCE_RESOLUTION = 256


def contract_for(n_vox: int, extent_kpc: float = EXTENT_KPC) -> CC.TargetContract:
    """A target contract identical to the canonical one except for the voxel count."""
    return CC.TargetContract(extent_kpc=extent_kpc, n_vox=n_vox)


def deposit(rel_kpc: np.ndarray, mass: np.ndarray, n_vox: int,
            extent_kpc: float = EXTENT_KPC) -> Tuple[np.ndarray, Dict[str, object]]:
    """Deposit onto an ``n_vox`` cube with the canonical deposition contract."""
    return CC.voxelise(rel_kpc, mass, contract_for(n_vox, extent_kpc))


def conservative_downsample(grid: np.ndarray, factor: int) -> np.ndarray:
    """Block-sum voxel masses; the result is a mass per coarser voxel, not a density."""
    if factor <= 0 or grid.shape[0] % factor:
        raise ValueError(f"factor {factor} does not divide grid size {grid.shape[0]}")
    if not np.allclose(grid.shape, grid.shape[0]):
        raise ValueError("only cubic grids are supported")
    n = grid.shape[0] // factor
    return grid.reshape(n, factor, n, factor, n, factor).sum(axis=(1, 3, 5))


def density(grid: np.ndarray, n_vox: int, extent_kpc: float = EXTENT_KPC) -> np.ndarray:
    """``Msun/kpc^3`` from ``Msun`` per voxel; the only legitimate conversion."""
    voxel = (extent_kpc / n_vox) ** 3
    return grid / voxel


def checksum(grid: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(grid, dtype=np.float64).tobytes()).hexdigest()


# --------------------------------------------------------------------- diagnostics
def voxel_radius(n_vox: int, extent_kpc: float = EXTENT_KPC) -> np.ndarray:
    centres = (np.arange(n_vox) + 0.5) / n_vox * extent_kpc - extent_kpc / 2.0
    zz, yy, xx = np.meshgrid(centres, centres, centres, indexing="ij")
    return np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)


def radial_profile(grid: np.ndarray, n_bins: int = 24) -> Dict[str, List[float]]:
    """Mass per spherical shell and cumulative mass fraction."""
    n = grid.shape[0]
    radius = voxel_radius(n)
    bin_width = (EXTENT_KPC / 2.0) / n_bins
    index = np.clip((radius / bin_width).astype(int), 0, n_bins - 1)
    mass = np.bincount(index.ravel(), weights=grid.ravel(), minlength=n_bins)
    centres = (np.arange(n_bins) + 0.5) * bin_width
    total = mass.sum()
    cumulative = np.cumsum(mass) / total if total > 0 else np.zeros(n_bins)
    return {"r_kpc": [float(c) for c in centres],
            "shell_mass_msun": [float(m) for m in mass],
            "cumulative_fraction": [float(c) for c in cumulative]}


def half_mass_radius(grid: np.ndarray) -> float:
    profile = radial_profile(grid)
    cumulative = np.asarray(profile["cumulative_fraction"])
    centres = np.asarray(profile["r_kpc"])
    if cumulative.size == 0 or cumulative[-1] <= 0:
        return float("nan")
    index = int(np.searchsorted(cumulative, 0.5))
    return float(centres[min(index, centres.size - 1)])


def occupancy(grid: np.ndarray) -> Dict[str, float]:
    mass = grid.ravel()
    occupied = mass > 0
    return {
        "empty_voxel_fraction": float(1.0 - occupied.mean()),
        "occupied_voxels": int(occupied.sum()),
        "mass_per_occupied_voxel_median_msun": float(np.median(mass[occupied]))
        if occupied.any() else 0.0,
        "mass_per_occupied_voxel_p99_msun": float(np.percentile(mass[occupied], 99))
        if occupied.any() else 0.0,
        "mass_fraction_in_top_1pct_voxels": float(
            np.sort(mass)[::-1][:max(int(0.01 * mass.size), 1)].sum() / mass.sum())
        if mass.sum() > 0 else 0.0,
    }


def second_moments(grid: np.ndarray) -> Dict[str, float]:
    """Eigenvalue ratios of the mass-weighted inertia tensor (shape indicators)."""
    n = grid.shape[0]
    centres = (np.arange(n) + 0.5) / n * EXTENT_KPC - EXTENT_KPC / 2.0
    zz, yy, xx = np.meshgrid(centres, centres, centres, indexing="ij")
    total = grid.sum()
    if total <= 0:
        return {"q_b_over_a": float("nan"), "s_c_over_a": float("nan")}
    coords = np.stack([xx, yy, zz])
    cov = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            cov[i, j] = float((coords[i] * coords[j] * grid).sum() / total)
    eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    return {"rms_axes_kpc": [float(np.sqrt(v)) for v in eigenvalues],
            "q_b_over_a": float(np.sqrt(eigenvalues[1] / eigenvalues[0])),
            "s_c_over_a": float(np.sqrt(eigenvalues[2] / eigenvalues[0]))}


def m2_amplitude(grid: np.ndarray, n_bins: int = 8) -> Dict[str, List[float]]:
    """Non-axisymmetric power in cylindrical shells: ``|sum m e^{2 i phi}| / sum m``."""
    n = grid.shape[0]
    centres = (np.arange(n) + 0.5) / n * EXTENT_KPC - EXTENT_KPC / 2.0
    zz, yy, xx = np.meshgrid(centres, centres, centres, indexing="ij")
    radius = np.sqrt(xx ** 2 + yy ** 2)
    phi = np.arctan2(yy, xx)
    width = (EXTENT_KPC / 2.0) / n_bins
    index = np.clip((radius / width).astype(int), 0, n_bins - 1)
    out = []
    for shell in range(n_bins):
        select = index == shell
        mass = grid[select]
        total = mass.sum()
        if total <= 0:
            out.append(float("nan"))
            continue
        amplitude = np.abs(np.sum(mass * np.exp(2j * phi[select]))) / total
        out.append(float(amplitude))
    return {"shell_r_kpc": [float((i + 0.5) * width) for i in range(n_bins)],
            "m2_amplitude": out}


def power_spectrum(grid: np.ndarray, n_bins: int = 12) -> Dict[str, List[float]]:
    """Radially binned 3D power spectrum of the mass field (dimensionless shape statistic)."""
    n = grid.shape[0]
    field = np.fft.rfftn(grid.astype(np.float64))
    power = np.abs(field) ** 2
    kx = np.fft.fftfreq(n)[:, None, None]
    ky = np.fft.fftfreq(n)[None, :, None]
    kz = np.fft.rfftfreq(n)[None, None, :]
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    bins = np.linspace(0.0, 0.5 * np.sqrt(3), n_bins + 1)
    index = np.clip(np.digitize(k.ravel(), bins) - 1, 0, n_bins - 1)
    binned = np.bincount(index, weights=power.ravel(), minlength=n_bins)
    counts = np.bincount(index, minlength=n_bins)
    mean_power = np.divide(binned, counts, out=np.zeros(n_bins), where=counts > 0)
    total = mean_power.sum()
    return {"k_cycles_per_voxel": [float((bins[i] + bins[i + 1]) / 2) for i in range(n_bins)],
            "mean_power_normalised": [float(v / total) if total > 0 else 0.0
                                      for v in mean_power]}


def gaussian_smooth(grid: np.ndarray, sigma_vox: float) -> np.ndarray:
    """Periodic Gaussian smoothing in Fourier space (deterministic)."""
    n = grid.shape[0]
    kx = np.fft.fftfreq(n)[:, None, None]
    ky = np.fft.fftfreq(n)[None, :, None]
    kz = np.fft.rfftfreq(n)[None, None, :]
    kernel = np.exp(-2 * (np.pi * sigma_vox) ** 2 * (kx ** 2 + ky ** 2 + kz ** 2))
    return np.fft.irfftn(np.fft.rfftn(grid) * kernel, s=grid.shape, axes=(0, 1, 2))


def relative_l1(first: np.ndarray, second: np.ndarray) -> float:
    """Mass-weighted relative L1 difference between two mass grids of equal total mass."""
    total = 0.5 * (first.sum() + second.sum())
    if total <= 0:
        return float("nan")
    return float(np.abs(first - second).sum() / total)


def comparison_resolution(first: int, second: int) -> int:
    """The coarsest grid that both resolutions tile exactly (their greatest common divisor).

    Comparing a 96-voxel grid with a 256-voxel grid cannot be done at either grid; both are
    conservatively block-summed onto the common 32-voxel grid, so the comparison stays a
    like-for-like comparison of masses and never an interpolation.
    """
    common = math.gcd(int(first), int(second))
    if common < 2:
        raise ValueError(f"{first} and {second} share no usable common grid")
    return common


def compare_direct_and_downsampled(direct: np.ndarray, fine: np.ndarray,
                                   fine_resolution: int,
                                   coarse_resolution: Optional[int] = None) -> Dict[str, float]:
    """Compare a directly deposited grid with a conservatively downsampled fine one."""
    coarse = coarse_resolution or direct.shape[0]
    common = comparison_resolution(coarse, fine_resolution)
    direct_grid = direct if direct.shape[0] == common else \
        conservative_downsample(direct, direct.shape[0] // common)
    downsampled = fine if fine.shape[0] == common else \
        conservative_downsample(fine, fine_resolution // common)
    return {
        "comparison_resolution": common,
        "factor_fine": fine_resolution // common,
        "factor_coarse": coarse // common,
        "direct_mass_msun": float(direct_grid.sum()),
        "downsampled_mass_msun": float(downsampled.sum()),
        "mass_difference_msun": float(downsampled.sum() - direct_grid.sum()),
        "relative_l1": relative_l1(direct_grid, downsampled),
        "peak_voxel_direct_msun": float(direct_grid.max()),
        "peak_voxel_downsampled_msun": float(downsampled.max()),
        "peak_ratio": float(downsampled.max() / direct_grid.max())
        if direct_grid.max() > 0 else float("nan"),
    }


def common_scale_difference(first: np.ndarray, second: np.ndarray,
                            first_resolution: int, second_resolution: int,
                            sigma_kpc: float = 2.0) -> Dict[str, float]:
    """Compare two resolutions after smoothing both to one physical scale."""
    factor_a = sigma_kpc / (EXTENT_KPC / first_resolution)
    factor_b = sigma_kpc / (EXTENT_KPC / second_resolution)
    common = comparison_resolution(first_resolution, second_resolution)
    smooth_a = conservative_downsample(gaussian_smooth(first, factor_a),
                                       first_resolution // common)
    smooth_b = conservative_downsample(gaussian_smooth(second, factor_b),
                                       second_resolution // common)
    return {"sigma_kpc": sigma_kpc,
            "relative_l1_after_smoothing": relative_l1(smooth_a, smooth_b),
            "comparison_resolution": common,
            "voxel_kpc_at_comparison": EXTENT_KPC / common}


def resolution_study(rel_kpc: np.ndarray, mass: np.ndarray,
                     resolutions: Sequence[int] = RESOLUTIONS,
                     reference: Optional[int] = REFERENCE_RESOLUTION) -> Dict[str, object]:
    """Full deterministic resolution comparison for one galaxy."""
    grids: Dict[int, np.ndarray] = {}
    rows: Dict[str, Dict[str, object]] = {}
    for n in resolutions:
        grid, diagnostics = deposit(rel_kpc, mass, n)
        grids[n] = grid
        rows[str(n)] = {
            "n_vox": n,
            "voxel_kpc": EXTENT_KPC / n,
            "voxel_volume_kpc3": (EXTENT_KPC / n) ** 3,
            "shape": list(grid.shape),
            "checksum": checksum(grid),
            "total_mass_msun": float(grid.sum()),
            "concentration": half_mass_radius(grid),
            "occupancy": occupancy(grid),
            "second_moments": second_moments(grid),
            "m2": m2_amplitude(grid),
            "conservation": diagnostics,
        }
    if reference is not None and reference > max(resolutions):
        grid_ref, diag_ref = deposit(rel_kpc, mass, reference)
        grids[reference] = grid_ref
        rows[str(reference)] = {
            "n_vox": reference,
            "voxel_kpc": EXTENT_KPC / reference,
            "voxel_volume_kpc3": (EXTENT_KPC / reference) ** 3,
            "shape": list(grid_ref.shape),
            "checksum": checksum(grid_ref),
            "total_mass_msun": float(grid_ref.sum()),
            "concentration": half_mass_radius(grid_ref),
            "occupancy": occupancy(grid_ref),
            "second_moments": second_moments(grid_ref),
            "m2": m2_amplitude(grid_ref),
            "conservation": diag_ref,
        }

    finest = max(grids)
    comparisons = {}
    for n in resolutions:
        if n == finest:
            continue
        comparisons[f"direct_{n}_vs_downsampled_{finest}"] = compare_direct_and_downsampled(
            grids[n], grids[finest], finest, n)
    scale_comparisons = {}
    for n in resolutions:
        if n == 64:
            continue
        scale_comparisons[f"64_vs_{n}_at_2kpc"] = common_scale_difference(
            grids[64], grids[n], 64, n, sigma_kpc=2.0)
    return {
        "resolutions": rows,
        "comparisons": comparisons,
        "common_scale": scale_comparisons,
        "power_spectrum": {str(n): power_spectrum(grids[n])
                           for n in resolutions if n <= 128},
        "radial_profiles": {str(n): radial_profile(grids[n]) for n in resolutions},
        "finest_reference": finest,
        "note": ("the finest grid is a numerical reference, not ground truth: particle "
                 "sampling and finite simulation resolution persist at every grid size"),
    }
