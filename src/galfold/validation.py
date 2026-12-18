"""Validation utilities for comparing projected stellar-mass maps.

These routines support the geometric-pairing gate: an independent projection of
the PartType4 stellar particles must reproduce an external reference map (for
example the TNG50-SKIRT Atlas stellar surface-mass-density product) before the
pair may be used as a training example.

Two maps are rarely directly comparable. The particle projection is discrete
and shot-noise dominated at the pixel scale, while a radiative-transfer
reference map integrates a smoothed three-dimensional medium. Both are
therefore brought to a common effective resolution before comparison, and the
comparison reports several independent statistics rather than a single score.

Nothing here models light. These are mass-map comparisons; a SKIRT broadband
image is a luminosity map and must not be passed in as if it were a mass map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _gaussian_kernel(sigma_pixels: float, truncate: float = 4.0) -> FloatArray:
    if not np.isfinite(sigma_pixels) or sigma_pixels <= 0:
        raise ValueError("sigma_pixels must be a positive finite number.")
    radius = max(1, int(np.ceil(truncate * sigma_pixels)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_pixels) ** 2)
    return kernel / kernel.sum()


def _convolve_separable(image: FloatArray, kernel: FloatArray) -> FloatArray:
    """Convolve with a separable kernel using edge-value padding."""
    pad = len(kernel) // 2
    padded = np.pad(image, pad, mode="edge")
    rows = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, rows)


def smooth_map(image: FloatArray, sigma_pixels: float) -> FloatArray:
    """Gaussian-smooth a map while conserving its total signal exactly."""
    data = np.asarray(image, dtype=np.float64)
    if data.ndim != 2 or data.size == 0:
        raise ValueError("image must be a non-empty 2D array.")
    if not np.isfinite(data).all():
        raise ValueError("image must be finite.")
    if sigma_pixels == 0:
        return data.copy()
    kernel = _gaussian_kernel(sigma_pixels)
    numerator = _convolve_separable(data, kernel)
    denominator = _convolve_separable(np.ones_like(data), kernel)
    smoothed = numerator / denominator
    total_in = float(np.sum(data))
    total_out = float(np.sum(smoothed))
    if total_out > 0:
        smoothed *= total_in / total_out
    return smoothed


def radial_profile(image: FloatArray, extent_kpc: Tuple[float, float], bins: int = 24) -> Dict[str, FloatArray]:
    """Mass-weighted radial profile about the geometric centre of the map."""
    data = np.asarray(image, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("image must be 2D.")
    lo, hi = map(float, extent_kpc)
    if not lo < hi:
        raise ValueError("extent must satisfy lo < hi.")
    n = data.shape[0]
    if data.shape[0] != data.shape[1]:
        raise ValueError("radial_profile requires a square map.")
    pixel = (hi - lo) / n
    centres = lo + (np.arange(n) + 0.5) * pixel
    xx, yy = np.meshgrid(centres, centres, indexing="xy")
    mid = 0.5 * (lo + hi)
    radius = np.hypot(xx - mid, yy - mid)
    edges = np.linspace(0.0, float(np.max(radius)), bins + 1)
    shell, _ = np.histogram(radius.ravel(), bins=edges, weights=data.ravel())
    total = float(np.sum(data))
    cumulative = np.cumsum(shell)
    fraction = cumulative / total if total > 0 else np.zeros_like(cumulative)
    centres_r = np.sqrt(np.maximum(edges[:-1] * edges[1:], 0.0))
    return {"edges_kpc": edges, "radius_kpc": centres_r,
            "annulus_mass": shell, "cumulative_fraction": fraction}


@dataclass(frozen=True)
class MapComparison:
    """Outcome of comparing a projected mass map against a reference map."""
    total_ours: float
    total_reference: float
    mass_ratio: float
    pearson_r: float
    normalized_rms: float
    centroid_offset_pixels: float
    profile_ratio_p95: float
    sigma_pixels: float
    valid_pixels: int
    diagnostics: Dict[str, float] = field(default_factory=dict)


def compare_maps(ours: FloatArray, reference: FloatArray, *, sigma_pixels: float,
                 valid_mask: Optional[NDArray[np.bool_]] = None) -> MapComparison:
    """Compare two mass maps at a common effective resolution."""
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim != 2:
        raise ValueError("maps must be 2D.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("maps must be finite.")
    sa, sb = smooth_map(a, sigma_pixels), smooth_map(b, sigma_pixels)
    mask = np.ones_like(sa, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if mask.shape != sa.shape:
        raise ValueError("valid_mask must match the map shape.")
    if not mask.any():
        raise ValueError("valid_mask selects no pixels.")
    x, y = sa[mask], sb[mask]
    total_a, total_b = float(np.sum(a)), float(np.sum(b))
    mass_ratio = total_a / total_b if total_b > 0 else float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    denominator = float(np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2)))
    pearson = float(np.sum(xc * yc) / denominator) if denominator > 0 else float("nan")
    scale = float(np.sqrt(np.mean(y ** 2)))
    nrmse = float(np.sqrt(np.mean((x - y) ** 2)) / scale) if scale > 0 else float("nan")
    def _centroid(image: FloatArray):
        total = float(image.sum())
        if total <= 0: return (float("nan"), float("nan"))
        idx = np.arange(image.shape[0], dtype=np.float64)
        return (float((image.sum(axis=1) * idx).sum() / total),
                float((image.sum(axis=0) * idx).sum() / total))
    cxa, cya = _centroid(sa * mask); cxb, cyb = _centroid(sb * mask)
    offset = float(np.hypot(cxa - cxb, cya - cyb))
    prof_a = radial_profile(sa * mask, (0.0, float(mask.shape[0])))
    prof_b = radial_profile(sb * mask, (0.0, float(mask.shape[0])))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prof_b["annulus_mass"] > 0,
                         prof_a["annulus_mass"] / prof_b["annulus_mass"], np.nan)
    finite = ratio[np.isfinite(ratio)]
    p95 = float(np.percentile(np.abs(finite - 1.0), 95)) if finite.size else float("nan")
    return MapComparison(total_a, total_b, mass_ratio, pearson, nrmse, offset,
                         p95, float(sigma_pixels), int(mask.sum()),
                         {"mean_ours": float(x.mean()), "mean_reference": float(y.mean())})
