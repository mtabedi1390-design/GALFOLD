#!/usr/bin/env python3
"""GALFOLD Phase 0.3 - Controlled Ellipsoidal Shape Estimator Comparison.

Compares three ellipsoidal shape estimators against the same canonical
TNG50-1 galaxy particle dataset:

  Variant A - Legacy baseline (cell 13 of Untitled.ipynb):
      selection centred on the original catalog position;
      convergence on axis-ratio stability AND particle-count equality.

  Variant B - Fixed-centre + membership convergence:
      same centering as A;
      convergence on axis-ratio stability AND Boolean mask equality.

  Variant C - Centroid-recentred + membership convergence:
      ellipsoid re-centred each iteration on the selected particles'
      mass-weighted centroid;
      convergence on axis-ratio stability AND Boolean mask equality.

Designed to run in TNG JupyterLab against the canonical HDF5 file.
Read-only with respect to the input HDF5 ('r' mode, never modified).
Only NumPy, h5py and the Python standard library are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Mathematical contract (identical across all variants)
# ---------------------------------------------------------------------------

DEFAULT_RHALF_KPC = 3.2259019244058598  # kpc, catalog value (cell 8)
APERTURE_FACTORS: List[int] = [1, 2, 5, 10, 20, 50]
TOL = 1e-5
MAX_ITER = 100
MIN_PARTICLES = 100
TOTAL_MASS_REL_TOL = 1e-3
DEGENERACY_GAP_TOL = 1e-3

EXPECTED_TOTAL_MASS_MSUN = 6.131254e10
EXPECTED_PARTICLE_COUNT = 1_073_719

DEFAULT_INPUT_PATH = (
    "/home/tnguser/galfold/data/processed/"
    "TNG50-1_snap099_subhalo503987_canonical_v1.h5"
)

COORD_DATASET = "Coordinates_physical_kpc"
MASS_DATASET = "Masses_Msun"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def load_and_validate_input(input_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input HDF5 not found: {input_path}")

    metadata: Dict = {
        "input_path": str(input_path),
        "sha256": sha256_file(input_path),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with h5py.File(input_path, "r") as fh:
        if COORD_DATASET not in fh:
            raise KeyError(f"Dataset {COORD_DATASET!r} not found in {input_path}")
        if MASS_DATASET not in fh:
            raise KeyError(f"Dataset {MASS_DATASET!r} not found in {input_path}")

        coord_ds = fh[COORD_DATASET]
        mass_ds = fh[MASS_DATASET]

        metadata["coord_shape"] = list(coord_ds.shape)
        metadata["mass_shape"] = list(mass_ds.shape)
        metadata["coord_dtype"] = str(coord_ds.dtype)
        metadata["mass_dtype"] = str(mass_ds.dtype)

        if len(coord_ds.shape) != 2 or coord_ds.shape[1] != 3:
            raise ValueError(
                f"Expected {COORD_DATASET} shape (N, 3), got {coord_ds.shape}"
            )
        if len(mass_ds.shape) != 1:
            raise ValueError(
                f"Expected {MASS_DATASET} shape (N,), got {mass_ds.shape}"
            )
        if coord_ds.shape[0] != mass_ds.shape[0]:
            raise ValueError(
                f"Coordinate count ({coord_ds.shape[0]}) != mass count ({mass_ds.shape[0]})"
            )

        xyz = np.asarray(coord_ds[:], dtype=np.float64)
        mass = np.asarray(mass_ds[:], dtype=np.float64)

        if not np.all(np.isfinite(xyz)):
            raise ValueError("Coordinates contain non-finite values.")
        if not np.all(np.isfinite(mass)):
            raise ValueError("Masses contain non-finite values.")
        if not np.all(mass > 0):
            raise ValueError("All particle masses must be strictly positive.")

        n = int(mass.shape[0])
        total_mass = float(np.sum(mass, dtype=np.float64))

        metadata["particle_count"] = n
        metadata["total_mass_msun"] = total_mass
        metadata["coords_finite"] = bool(np.all(np.isfinite(xyz)))
        metadata["masses_finite"] = bool(np.all(np.isfinite(mass)))
        metadata["all_masses_positive"] = bool(np.all(mass > 0))

        mass_rel_err = abs(total_mass - EXPECTED_TOTAL_MASS_MSUN) / abs(
            EXPECTED_TOTAL_MASS_MSUN
        )
        metadata["expected_total_mass_msun"] = EXPECTED_TOTAL_MASS_MSUN
        metadata["total_mass_rel_error"] = mass_rel_err
        metadata["total_mass_within_tol"] = bool(mass_rel_err <= TOTAL_MASS_REL_TOL)
        if not metadata["total_mass_within_tol"]:
            raise ValueError(
                f"Total stellar mass {total_mass:.6e} Msun differs from "
                f"expected {EXPECTED_TOTAL_MASS_MSUN:.6e} Msun by "
                f"{mass_rel_err:.3e} (tolerance {TOTAL_MASS_REL_TOL})."
            )

        metadata["expected_particle_count"] = EXPECTED_PARTICLE_COUNT
        metadata["particle_count_matches_historical"] = bool(
            n == EXPECTED_PARTICLE_COUNT
        )

    return xyz, mass, metadata


def spectral_decompose(tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    eigenvalues = np.maximum(eigenvalues, 0.0)

    lam0, lam1, lam2 = float(eigenvalues[0]), float(eigenvalues[1]), float(eigenvalues[2])

    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    if lam0 <= 0.0 or lam1 <= 0.0:
        raise ValueError("Degenerate shape tensor: leading eigenvalues non-positive.")

    q = math.sqrt(lam1 / lam0)
    s = math.sqrt(lam2 / lam0)
    return eigenvalues, eigenvectors, q, s


def eigenvalue_gaps(eigenvalues: np.ndarray) -> Tuple[float, float]:
    lam0, lam1, lam2 = float(eigenvalues[0]), float(eigenvalues[1]), float(eigenvalues[2])
    gap01 = (lam0 - lam1) / lam0 if lam0 > 0 else 0.0
    gap12 = (lam1 - lam2) / lam1 if lam1 > 0 else 0.0
    return gap01, gap12


def orientation_stability(
    prev_axes: Optional[np.ndarray], curr_axes: np.ndarray
) -> Dict[str, float]:
    if prev_axes is None:
        return {
            "major_alignment": float("nan"),
            "intermediate_alignment": float("nan"),
            "minor_alignment": float("nan"),
            "subspace_projector_change": float("nan"),
        }
    prev_major = prev_axes[:, 0]
    prev_inter = prev_axes[:, 1]
    prev_minor = prev_axes[:, 2]
    curr_major = curr_axes[:, 0]
    curr_inter = curr_axes[:, 1]
    curr_minor = curr_axes[:, 2]
    major_alignment = abs(float(np.dot(prev_major, curr_major)))
    intermediate_alignment = abs(float(np.dot(prev_inter, curr_inter)))
    minor_alignment = abs(float(np.dot(prev_minor, curr_minor)))
    P_prev = np.outer(prev_major, prev_major) + np.outer(prev_inter, prev_inter)
    P_curr = np.outer(curr_major, curr_major) + np.outer(curr_inter, curr_inter)
    subspace_change = float(np.linalg.norm(P_curr - P_prev, ord="fro"))
    return {
        "major_alignment": major_alignment,
        "intermediate_alignment": intermediate_alignment,
        "minor_alignment": minor_alignment,
        "subspace_projector_change": subspace_change,
    }


def _initial_selection_mask(xyz: np.ndarray, R: float) -> np.ndarray:
    radius = np.linalg.norm(xyz, axis=1)
    return radius <= R


def _weighted_centroid(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.sum(x * m[:, None], axis=0) / m.sum()


def _mask_diagnostics(
    prev_mask: Optional[np.ndarray], curr_mask: np.ndarray
) -> Tuple[float, int, int, float]:
    if prev_mask is None:
        return float("nan"), 0, 0, float("nan")
    intersection = int(np.count_nonzero(prev_mask & curr_mask))
    union = int(np.count_nonzero(prev_mask | curr_mask))
    jaccard = intersection / union if union > 0 else float("nan")
    entering = int(np.count_nonzero((~prev_mask) & curr_mask))
    leaving = int(np.count_nonzero(prev_mask & (~curr_mask)))
    prev_n = int(np.count_nonzero(prev_mask))
    change_fraction = (entering + leaving) / prev_n if prev_n > 0 else float("nan")
    return jaccard, entering, leaving, change_fraction


def run_ellipsoidal_estimator(
    xyz: np.ndarray,
    mass: np.ndarray,
    R: float,
    variant: str,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
    min_particles: int = MIN_PARTICLES,
    rhalf_kpc: float = DEFAULT_RHALF_KPC,
) -> Tuple[Dict, List[Dict]]:
    if variant not in ("A", "B", "C"):
        raise ValueError(f"Unknown variant: {variant!r}")

    n_total = int(xyz.shape[0])
    total_mass = float(np.sum(mass, dtype=np.float64))

    rows: List[Dict] = []
    seen_masks: Dict[bytes, int] = {}

    q, s = 1.0, 1.0
    axes = np.eye(3)
    prev_axes: Optional[np.ndarray] = None

    center = np.zeros(3, dtype=np.float64)
    prev_center: Optional[np.ndarray] = None

    selected = _initial_selection_mask(xyz, R)
    if int(np.count_nonzero(selected)) < min_particles:
        raise ValueError(
            f"Insufficient particles in initial aperture R={R:.6f} kpc."
        )

    previous_n = -1
    converged = False
    cycle = False
    converged_at: Optional[int] = None

    def _record_row(
        iteration: int,
        q_val: float,
        s_val: float,
        mask: np.ndarray,
        centre: np.ndarray,
        centre_disp: float,
        delta: float,
        mask_equal: Optional[bool],
        jaccard: float,
        entering: int,
        leaving: int,
        change_fraction: float,
        eigenvalues: np.ndarray,
        axes_mat: np.ndarray,
        prev_axes_mat: Optional[np.ndarray],
        stopped: bool,
        stopped_cycle: bool,
    ) -> None:
        gap01, gap12 = eigenvalue_gaps(eigenvalues)
        orient = orientation_stability(prev_axes_mat, axes_mat)
        rows.append(
            {
                "variant": variant,
                "rhalf_factor": R / rhalf_kpc,
                "R_kpc": R,
                "iteration": iteration,
                "q": q_val,
                "s": s_val,
                "particle_count": int(np.count_nonzero(mask)),
                "center_x": float(centre[0]),
                "center_y": float(centre[1]),
                "center_z": float(centre[2]),
                "center_displacement_kpc": centre_disp,
                "axis_ratio_delta": delta,
                "mask_equal": mask_equal,
                "jaccard": jaccard,
                "entering": entering,
                "leaving": leaving,
                "membership_change_fraction": change_fraction,
                "gap01": gap01,
                "gap12": gap12,
                "major_alignment": orient["major_alignment"],
                "intermediate_alignment": orient["intermediate_alignment"],
                "minor_alignment": orient["minor_alignment"],
                "subspace_projector_change": orient["subspace_projector_change"],
                "converged": bool(stopped),
                "cycle_detected": bool(stopped_cycle),
            }
        )

    # Iteration 0: initial spherical selection (q = s = 1).
    init_centre = _weighted_centroid(xyz[selected], mass[selected])
    _record_row(
        iteration=0,
        q_val=1.0,
        s_val=1.0,
        mask=selected,
        centre=init_centre,
        centre_disp=float("nan"),
        delta=float("nan"),
        mask_equal=None,
        jaccard=float("nan"),
        entering=0,
        leaving=0,
        change_fraction=float("nan"),
        eigenvalues=np.array([1.0, 1.0, 1.0]),
        axes_mat=np.eye(3),
        prev_axes_mat=None,
        stopped=False,
        stopped_cycle=False,
    )

    prev_mask = selected.copy()
    previous_n = -1  # matches cell 13: first loop iteration cannot converge
    seen_masks[np.ascontiguousarray(selected).tobytes()] = 0

    # Iterative refinement.
    for iteration in range(1, max_iter + 1):
        a = R / (q * s) ** (1.0 / 3.0)
        b = q * a
        c = s * a

        if variant == "C":
            relative = xyz - center
            local = relative @ axes
        else:
            local = xyz @ axes

        ell_radius = np.sqrt(
            local[:, 0] ** 2
            + local[:, 1] ** 2 / q ** 2
            + local[:, 2] ** 2 / s ** 2
        )
        selected = ell_radius <= a

        n_sel = int(np.count_nonzero(selected))
        if n_sel < min_particles:
            raise ValueError(
                f"Too few particles during iteration {iteration} (n={n_sel})."
            )

        x = xyz[selected]
        m = mass[selected]
        centre = _weighted_centroid(x, m)

        if variant == "C":
            centre_disp = float(np.linalg.norm(centre - center))
            center = centre
            prev_center = centre
        else:
            centre_disp = (
                float(np.linalg.norm(centre - prev_center))
                if prev_center is not None
                else float("nan")
            )
            prev_center = centre

        dx = x - centre
        tensor = (dx.T @ (dx * m[:, None])) / m.sum()

        eigenvalues, eigenvectors, q_new, s_new = spectral_decompose(tensor)
        delta = max(abs(q_new - q), abs(s_new - s))

        mask_equal = np.array_equal(selected, prev_mask)
        jaccard, entering, leaving, change_fraction = _mask_diagnostics(
            prev_mask, selected
        )

        mask_bytes = np.ascontiguousarray(selected).tobytes()
        cycle = False
        if mask_bytes in seen_masks and seen_masks[mask_bytes] != iteration - 1:
            cycle = True

        stopped = False
        stopped_cycle = False

        if variant == "A":
            if delta < tol and n_sel == previous_n:
                converged = True
                stopped = True
                converged_at = iteration
        else:
            if delta < tol and mask_equal:
                converged = True
                stopped = True
                converged_at = iteration

        if cycle and not stopped:
            stopped_cycle = True
            converged = False

        _record_row(
            iteration=iteration,
            q_val=q_new,
            s_val=s_new,
            mask=selected,
            centre=center,
            centre_disp=centre_disp,
            delta=delta,
            mask_equal=mask_equal,
            jaccard=jaccard,
            entering=entering,
            leaving=leaving,
            change_fraction=change_fraction,
            eigenvalues=eigenvalues,
            axes_mat=eigenvectors,
            prev_axes_mat=prev_axes,
            stopped=stopped,
            stopped_cycle=stopped_cycle,
        )

        if stopped:
            break

        q, s = q_new, s_new
        axes = eigenvectors
        prev_axes = eigenvectors
        prev_mask = selected.copy()
        previous_n = n_sel
        seen_masks[mask_bytes] = iteration

    final_centre = center
    result = {
        "variant": variant,
        "rhalf_factor": R / rhalf_kpc,
        "R_kpc": R,
        "N": int(np.count_nonzero(selected)),
        "b_a": float(q),
        "c_a": float(s),
        "centroid_offset_kpc": float(np.linalg.norm(final_centre)),
        "iterations": int(converged_at if converged_at is not None else max_iter),
        "axis_ratio_converged": bool(converged and not cycle),
        "membership_converged": bool(
            (variant == "A" and converged)
            or (variant in ("B", "C") and converged and not cycle)
        ),
        "final_q": float(q),
        "final_s": float(s),
        "mass_Msun": float(np.sum(mass[selected], dtype=np.float64)),
        "total_input_mass_Msun": total_mass,
        "input_particle_count": n_total,
        "converged": bool(converged and not cycle),
        "cycle_detected": bool(cycle),
        "converged_at": converged_at,
    }
    return result, rows


def run_all_apertures(
    xyz: np.ndarray,
    mass: np.ndarray,
    rhalf_kpc: float = DEFAULT_RHALF_KPC,
    aperture_factors: Optional[List[int]] = None,
) -> Tuple[List[Dict], List[Dict]]:
    if aperture_factors is None:
        aperture_factors = list(APERTURE_FACTORS)
    summary_rows: List[Dict] = []
    iteration_rows: List[Dict] = []
    for factor in aperture_factors:
        R = factor * rhalf_kpc
        for variant in ("A", "B", "C"):
            result, rows = run_ellipsoidal_estimator(
                xyz=xyz,
                mass=mass,
                R=R,
                variant=variant,
                rhalf_kpc=rhalf_kpc,
            )
            summary_rows.append(result)
            iteration_rows.extend(rows)
    return summary_rows, iteration_rows


def _nan_to_str(value) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(float(value)):
            return ""
    except TypeError:
        pass
    return f"{value}"


def write_summary_csv(summary_rows: List[Dict], output_dir: Path) -> Path:
    columns = [
        "variant",
        "rhalf_factor",
        "R_kpc",
        "N",
        "b_a",
        "c_a",
        "centroid_offset_kpc",
        "iterations",
        "axis_ratio_converged",
        "membership_converged",
        "final_q",
        "final_s",
        "mass_Msun",
        "converged",
        "cycle_detected",
        "converged_at",
    ]
    path = output_dir / "ellipsoidal_comparison_summary.csv"
    with open(path, "w", newline="") as fh:
        fh.write(",".join(columns) + "\n")
        for row in summary_rows:
            fh.write(
                ",".join(str(row.get(col, "")) for col in columns) + "\n"
            )
    return path


def write_iterations_csv(iteration_rows: List[Dict], output_dir: Path) -> Path:
    columns = [
        "variant",
        "rhalf_factor",
        "R_kpc",
        "iteration",
        "q",
        "s",
        "particle_count",
        "center_x",
        "center_y",
        "center_z",
        "center_displacement_kpc",
        "axis_ratio_delta",
        "mask_equal",
        "jaccard",
        "entering",
        "leaving",
        "membership_change_fraction",
        "gap01",
        "gap12",
        "major_alignment",
        "intermediate_alignment",
        "minor_alignment",
        "subspace_projector_change",
        "converged",
        "cycle_detected",
    ]
    path = output_dir / "ellipsoidal_comparison_iterations.csv"
    with open(path, "w", newline="") as fh:
        fh.write(",".join(columns) + "\n")
        for row in iteration_rows:
            fh.write(",".join(_nan_to_str(row.get(col, "")) for col in columns) + "\n")
    return path


def write_metadata_json(
    metadata: Dict, aperture_factors: List[int], output_dir: Path
) -> Path:
    out = {
        "input_path": metadata.get("input_path"),
        "sha256": metadata.get("sha256"),
        "checked_at_utc": metadata.get("checked_at_utc"),
        "coord_shape": metadata.get("coord_shape"),
        "mass_shape": metadata.get("mass_shape"),
        "coord_dtype": metadata.get("coord_dtype"),
        "mass_dtype": metadata.get("mass_dtype"),
        "particle_count": metadata.get("particle_count"),
        "total_mass_msun": metadata.get("total_mass_msun"),
        "expected_total_mass_msun": EXPECTED_TOTAL_MASS_MSUN,
        "total_mass_rel_error": metadata.get("total_mass_rel_error"),
        "total_mass_within_tol": metadata.get("total_mass_within_tol"),
        "total_mass_rel_tol": TOTAL_MASS_REL_TOL,
        "expected_particle_count": EXPECTED_PARTICLE_COUNT,
        "particle_count_matches_historical": metadata.get(
            "particle_count_matches_historical"
        ),
        "rhalf_kpc": DEFAULT_RHALF_KPC,
        "aperture_factors": aperture_factors,
        "TOL": TOL,
        "MAX_ITER": MAX_ITER,
        "MIN_PARTICLES": MIN_PARTICLES,
        "degeneracy_gap_tol": DEGENERACY_GAP_TOL,
        "variants": {
            "A": "Legacy baseline: catalog-centred selection; convergence on "
                 "axis-ratio stability AND particle-count equality (cell 13).",
            "B": "Fixed-centre + membership convergence: catalog-centred "
                 "selection; convergence on axis-ratio stability AND Boolean "
                 "mask equality.",
            "C": "Centroid-recentred + membership convergence: ellipsoid "
                 "re-centred on selected-particle centroid each iteration; "
                 "convergence on axis-ratio stability AND Boolean mask "
                 "equality.",
        },
    }
    path = output_dir / "ellipsoidal_comparison_metadata.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    return path


def write_report(
    summary_rows: List[Dict],
    iteration_rows: List[Dict],
    metadata: Dict,
    output_dir: Path,
) -> Path:
    lines: List[str] = []
    lines.append("# GALFOLD Phase 0.3 - Ellipsoidal Estimator Comparison Report")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "Controlled comparison of three ellipsoidal shape estimators against "
        "the canonical TNG50-1 snapshot 99 subhalo 503987 particle dataset."
    )
    lines.append("")
    lines.append("### Input provenance")
    input_path = metadata.get("input_path")
    sha256 = metadata.get("sha256")
    checked_at_utc = metadata.get("checked_at_utc")
    coord_shape = metadata.get("coord_shape")
    mass_shape = metadata.get("mass_shape")
    particle_count = metadata.get("particle_count")
    total_mass_msun = metadata.get("total_mass_msun")
    total_mass_rel_error = metadata.get("total_mass_rel_error")
    total_mass_within_tol = metadata.get("total_mass_within_tol")
    lines.append(f"- Input file: {input_path}")
    lines.append(f"- SHA-256: {sha256}")
    lines.append(f"- Checked at (UTC): {checked_at_utc}")
    lines.append(f"- Coordinate dataset shape: {coord_shape}")
    lines.append(f"- Mass dataset shape: {mass_shape}")
    lines.append(f"- Particle count: {particle_count}")
    lines.append(f"- Total stellar mass: {total_mass_msun:.6e} Msun")
    lines.append(
        f"- Expected total mass: {EXPECTED_TOTAL_MASS_MSUN:.6e} Msun "
        f"(rel. error {total_mass_rel_error:.3e}, "
        f"within tol {total_mass_within_tol})"
    )
    lines.append(f"- Half-mass radius: {DEFAULT_RHALF_KPC} kpc")
    lines.append(f"- Aperture factors (x Rhalf): {APERTURE_FACTORS}")
    lines.append(f"- TOL={TOL}, MAX_ITER={MAX_ITER}, MIN_PARTICLES={MIN_PARTICLES}")
    lines.append("")
    lines.append("## Variants")
    lines.append("")
    lines.append(
        "- **A - Legacy baseline**: catalog-centred selection; convergence on "
        "axis-ratio stability AND particle-count equality (cell 13)."
    )
    lines.append(
        "- **B - Fixed-centre + membership convergence**: same centering as "
        "A; convergence on axis-ratio stability AND Boolean mask equality."
    )
    lines.append(
        "- **C - Centroid-recentred + membership convergence**: ellipsoid "
        "re-centred on selected-particle centroid each iteration; convergence "
        "on axis-ratio stability AND Boolean mask equality."
    )
    lines.append("")
    lines.append("## Summary (six apertures x three variants = 18 rows)")
    lines.append("")
    lines.append(
        "| Variant | Rhalf factor | N | b/a | c/a | Centroid offset (kpc) | Iters | "
        "Axis-ratio conv. | Membership conv. | Converged | Cycle |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for row in summary_rows:
        lines.append(
            f"| {row['variant']} | {row['rhalf_factor']} | {row['N']:,} | "
            f"{row['b_a']:.4f} | {row['c_a']:.4f} | "
            f"{row['centroid_offset_kpc']:.4f} | {row['iterations']} | "
            f"{row['axis_ratio_converged']} | {row['membership_converged']} | "
            f"{row['converged']} | {row['cycle_detected']} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append(
        "- Variant A reproduces the historical cell-13 stopping rule (count "
        "equality). It is the legacy reference."
    )
    lines.append(
        "- Variants B and C replace count equality with exact Boolean mask "
        "equality; equal particle counts do not imply identical membership."
    )
    lines.append(
        "- Variant C recentres the ellipsoid on the iterated mass-weighted "
        "centroid each iteration; the original coordinate array is never "
        "mutated in place."
    )
    lines.append(
        "- Near-degenerate eigenvalues (small gap01/gap12) make major/"
        "intermediate axis orientation numerically unstable; those are not "
        "claimed as physically well determined."
    )
    lines.append("")
    lines.append("## Outputs")
    lines.append("- ellipsoidal_comparison_summary.csv")
    lines.append("- ellipsoidal_comparison_iterations.csv")
    lines.append("- ellipsoidal_comparison_metadata.json")
    lines.append("- ellipsoidal_comparison_report.md (this file)")
    lines.append("")
    lines.append(
        "No existing diagnostic CSV/PNG was modified. No HDF5 dataset or "
        "simulation data was committed."
    )
    path = output_dir / "ellipsoidal_comparison_report.md"
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GALFOLD Phase 0.3 controlled ellipsoidal estimator comparison."
    )
    parser.add_argument(
        "--input", default=DEFAULT_INPUT_PATH, help="Path to canonical HDF5 (read-only)."
    )
    parser.add_argument(
        "--output-dir", required=True, help="New output directory for results."
    )
    parser.add_argument(
        "--rhalf-kpc",
        type=float,
        default=DEFAULT_RHALF_KPC,
        help="Half-mass radius in kpc.",
    )
    parser.add_argument(
        "--aperture-factors",
        type=str,
        default="1,2,5,10,20,50",
        help="Comma-separated aperture factors (multiples of Rhalf).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists (will not overwrite): {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    aperture_factors = [
        int(tok.strip())
        for tok in args.aperture_factors.split(",")
        if tok.strip()
    ]

    xyz, mass, metadata = load_and_validate_input(input_path)

    summary_rows, iteration_rows = run_all_apertures(
        xyz=xyz,
        mass=mass,
        rhalf_kpc=args.rhalf_kpc,
        aperture_factors=aperture_factors,
    )

    write_summary_csv(summary_rows, output_dir)
    write_iterations_csv(iteration_rows, output_dir)
    write_metadata_json(metadata, aperture_factors, output_dir)
    write_report(summary_rows, iteration_rows, metadata, output_dir)

    print(f"Wrote {len(summary_rows)} summary rows to {output_dir}")
    print(f"Wrote {len(iteration_rows)} iteration rows to {output_dir}")
    print(f"Metadata: {output_dir / 'ellipsoidal_comparison_metadata.json'}")
    print(f"Report: {output_dir / 'ellipsoidal_comparison_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
