"""Scientific metrics for 3D stellar-mass reconstruction: shape, profiles, sizes.

Every function here is deliberately **axis-order agnostic**: the quantities
computed (total mass, radial profiles, half-mass radius, inertia-tensor axis
ratios, total-variation distance) are invariant under a shared permutation of
the array axes, so they give identical answers on the stored ``(x, y, z)`` cube
and the model's ``(z, y, x)`` cube. That property is what allows metrics to be
compared across the two model families without a third convention appearing.

Units: masses in whatever unit the array carries (Msun for canonical targets,
dimensionless for unit-sum ``prob`` fields — the derived quantities are ratios
either way); lengths in kpc, derived from ``voxel_kpc``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = [
    "voxel_radii_kpc",
    "enclosed_mass_profile",
    "half_mass_radius_kpc",
    "inertia_axis_ratios",
    "tv_distance",
    "radial_profile_error",
    "axis_ratio_error_dex",
    "coverage_1sigma",
    "summarise_rows",
    "stratify_rows",
    "paired_differences",
    "bootstrap_interval",
]


def voxel_radii_kpc(shape: Tuple[int, ...], voxel_kpc: float) -> np.ndarray:
    """Distance of every voxel centre from the cube centre, in kpc."""
    n = shape[0]
    coords = (np.arange(n) + 0.5) * voxel_kpc - 0.5 * n * voxel_kpc
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    return np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)


def enclosed_mass_profile(mass: np.ndarray, voxel_kpc: float,
                          edges_kpc: np.ndarray) -> np.ndarray:
    """Fraction of the total mass inside each radius edge (len(edges) values)."""
    arr = np.asarray(mass, dtype=np.float64)
    total = arr.sum()
    if total <= 0:
        raise ValueError("mass array has no positive total")
    radii = voxel_radii_kpc(arr.shape, voxel_kpc)
    flat_mass, flat_radius = arr.ravel(), radii.ravel()
    order = np.argsort(flat_radius)
    sorted_radius = flat_radius[order]
    cumulative = np.cumsum(flat_mass[order]) / total
    return np.interp(edges_kpc, sorted_radius, cumulative, left=0.0, right=1.0)


def half_mass_radius_kpc(mass: np.ndarray, voxel_kpc: float) -> float:
    """Radius enclosing half the mass, by linear interpolation on the sorted profile."""
    arr = np.asarray(mass, dtype=np.float64)
    total = arr.sum()
    if total <= 0:
        raise ValueError("mass array has no positive total")
    radii = voxel_radii_kpc(arr.shape, voxel_kpc)
    order = np.argsort(radii.ravel())
    sorted_radius = radii.ravel()[order]
    cumulative = np.cumsum(arr.ravel()[order]) / total
    return float(np.interp(0.5, cumulative, sorted_radius))


def inertia_axis_ratios(mass: np.ndarray) -> Tuple[float, float]:
    """Mass-weighted inertia-tensor axis ratios ``(b/a, c/a)``.

    Eigenvalues are sorted descending; ``b/a = sqrt(l2/l1)``, ``c/a = sqrt(l3/l1)``.
    These are invariant under reflections of the cube (a mirror image has the
    same inertia eigenvalues), which is the documented mirror-aware convention:
    axis ratios are reported without any orientation claim.
    """
    arr = np.asarray(mass, dtype=np.float64)
    if arr.sum() <= 0:
        raise ValueError("mass array has no positive total")
    n = arr.shape[0]
    spacing = 1.0 / n
    coords = (np.arange(n) + 0.5) * spacing - 0.5
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)     # (P, 3) in cube units
    weights = arr.ravel()
    centre = (weights @ points) / weights.sum()
    relative = points - centre
    inertia = (relative.T * weights) @ relative
    eigenvalues = np.linalg.eigvalsh(inertia)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    if eigenvalues[2] <= 0:
        raise ValueError("degenerate inertia tensor; axis ratios are undefined")
    l1, l2, l3 = eigenvalues[2], eigenvalues[1], eigenvalues[0]
    return float(np.sqrt(l2 / l1)), float(np.sqrt(l3 / l1))


def tv_distance(prob: np.ndarray, target_prob: np.ndarray) -> float:
    """Total-variation distance between two normalised cubes (half the L1)."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    t = np.asarray(target_prob, dtype=np.float64).ravel()
    return float(0.5 * np.abs(p - t).sum())


def radial_profile_error(prob: np.ndarray, target_prob: np.ndarray, voxel_kpc: float,
                         edges_kpc: np.ndarray) -> float:
    """Mean absolute difference of the enclosed-mass profile over the edges."""
    a = enclosed_mass_profile(prob, voxel_kpc, edges_kpc)
    b = enclosed_mass_profile(target_prob, voxel_kpc, edges_kpc)
    return float(np.abs(a - b).mean())


def axis_ratio_error_dex(predicted: Tuple[float, float],
                         truth: Tuple[float, float]) -> Dict[str, float]:
    """Absolute log errors of the axis ratios (dimensionless, log10)."""
    b_pred, c_pred = predicted
    b_true, c_true = truth
    return {
        "b_over_a_error_dex": float(abs(np.log10(b_pred / b_true))) if b_true > 0 else float("nan"),
        "c_over_a_error_dex": float(abs(np.log10(c_pred / c_true))) if c_true > 0 else float("nan"),
    }


def coverage_1sigma(log_mass_pred: float, log_mass_true: float,
                    log_sigma_total: float) -> bool:
    """Whether the true log-mass lies inside the predicted 1-sigma interval."""
    return bool(abs(log_mass_pred - log_mass_true) <= max(float(log_sigma_total), 1e-12))


# ------------------------------------------------------------------ aggregation
def _values(rows, key):
    return np.array([row[key] for row in rows if row.get(key) is not None], dtype=float)


def summarise_rows(rows) -> Dict[str, float]:
    """Aggregate per-galaxy rows into the reported summary statistics."""
    if not rows:
        return {"n": 0}
    log_mass_errors = np.abs(_values(rows, "log_mass_pred") - _values(rows, "log_mass_true"))
    masses = _values(rows, "log_mass_true")
    weights = np.exp(masses - masses.max())
    out = {
        "n": int(len(rows)),
        "median_abs_log_mass_error_dex": float(np.median(log_mass_errors / np.log(10.0))),
        "mass_weighted_abs_log_mass_error_dex": float(
            (weights * log_mass_errors).sum() / weights.sum() / np.log(10.0)),
        "max_abs_log_mass_error_dex": float(np.max(log_mass_errors) / np.log(10.0)),
        "median_tv": float(np.median(_values(rows, "tv"))),
        "median_r_half_error_kpc": float(np.median(np.abs(
            _values(rows, "r_half_pred_kpc") - _values(rows, "r_half_true_kpc")))),
        "median_radial_profile_error": float(np.median(_values(rows, "radial_profile_error"))),
        "coverage_1sigma": float(np.mean(_values(rows, "covered_1sigma"))),
        "median_sigma_total_dex": float(np.median(_values(rows, "sigma_total_dex"))),
    }
    b = _values(rows, "b_over_a_error_dex")
    c = _values(rows, "c_over_a_error_dex")
    if b.size:
        out["median_b_over_a_error_dex"] = float(np.median(b))
    if c.size:
        out["median_c_over_a_error_dex"] = float(np.median(c))
    return out


def stratify_rows(rows, retention_breaks=(0.95, 0.90)) -> Dict[str, Dict[str, float]]:
    """Summarise rows stratified by in-domain mass retention."""
    out: Dict[str, Dict[str, float]] = {}
    high, mid = retention_breaks[0], retention_breaks[1]
    buckets = {
        f"retention_gte_{high:.2f}": [r for r in rows if (r.get("retention") or 0.0) >= high],
        f"retention_{mid:.2f}_to_{high:.2f}": [
            r for r in rows if mid <= (r.get("retention") or 0.0) < high],
        f"retention_lt_{mid:.2f}": [r for r in rows if (r.get("retention") or 0.0) < mid],
    }
    for name, bucket in buckets.items():
        out[name] = {"n": len(bucket), **summarise_rows(bucket)}
    return out


def paired_differences(rows_a, rows_b, key: str) -> np.ndarray:
    """Per-galaxy differences ``metric(a) - metric(b)`` on matched galaxy ids."""
    by_id_b = {row["galaxy_id"]: row for row in rows_b}
    diffs = []
    for row in rows_a:
        other = by_id_b.get(row["galaxy_id"])
        if other is not None and row.get(key) is not None and other.get(key) is not None:
            diffs.append(float(row[key]) - float(other[key]))
    return np.array(diffs, dtype=float)


def bootstrap_interval(values: np.ndarray, statistic=np.median, n_resamples: int = 1000,
                       seed: int = 2027) -> Dict[str, float]:
    """Percentile bootstrap CI for a statistic (seeded, reproducible)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"n": 0, "estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    draws = np.array([statistic(rng.choice(values, size=values.size, replace=True))
                      for _ in range(n_resamples)])
    return {
        "n": int(values.size),
        "estimate": float(statistic(values)),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
    }
