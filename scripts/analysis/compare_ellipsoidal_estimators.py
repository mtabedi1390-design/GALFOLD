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
      convergence on axis-ratio stability AND Boolean mask equality AND
      centre stability.

A mandatory Variant A reproduction gate runs first: Variant A must reproduce
the historical cell-13 results (exact particle counts and iteration counts,
b/a and c/a within 1e-6 of the six-decimal reference) for all six apertures
before B or C are executed.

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
# Centre-stability criterion for Variant C: center_disp / R <= CENTER_TOL.
CENTER_TOL = TOL

EXPECTED_TOTAL_MASS_MSUN = 6.131254e10
EXPECTED_PARTICLE_COUNT = 1_073_719

# Gate tolerance for b/a and c/a. The historical notebook records its
# summary table with `display(summary.round(6))`, so the reference values
# below are known to six decimals and a rounding error of at most 5e-7.
# GATE_TOL = 1e-6 matches that recorded precision. This revision from the
# earlier four-decimal/5e-5 pairing is justified by docs/audits/
# PHASE_0_M1_RECOVERY_AUDIT.md section 3.1, which verified the six-decimal
# values as observed notebook output and confirmed the gate passing at 1e-6.
# The gate remains a determinism check, never a statistical agreement test
# (the particle-sampling floor on b/a is ~1e-3 to 5e-3; see the audit).
GATE_TOL = 1e-6

# Historical cell-13 reference values for Variant A (Untitled.ipynb,
# `display(summary.round(6))` table of cell 13).
HISTORICAL_REFERENCE: Dict[int, Dict] = {
    1: {"N": 575540, "b_a": 0.454728, "c_a": 0.320712, "iterations": 16},
    2: {"N": 835705, "b_a": 0.654349, "c_a": 0.242951, "iterations": 22},
    5: {"N": 1026534, "b_a": 0.959102, "c_a": 0.323840, "iterations": 9},
    10: {"N": 1048448, "b_a": 0.961870, "c_a": 0.422024, "iterations": 7},
    20: {"N": 1062599, "b_a": 0.670145, "c_a": 0.372519, "iterations": 22},
    50: {"N": 1072638, "b_a": 0.804787, "c_a": 0.401956, "iterations": 6},
}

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
    """Load the canonical HDF5 in read-only mode and enforce the data contract.

    The canonical particle count (1,073,719) is a hard requirement: execution
    stops before any estimator runs if it does not match.

    Returns (xyz, mass, metadata). Arrays are float64 copies of the stored
    data; they are never modified in place.
    """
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

        # STRICT canonical particle-count contract: fail before estimation.
        if n != EXPECTED_PARTICLE_COUNT:
            raise ValueError(
                f"Particle count {n} does not match the canonical contract "
                f"({EXPECTED_PARTICLE_COUNT}). Aborting before estimation."
            )

        metadata["particle_count"] = n
        metadata["total_mass_msun"] = total_mass
        metadata["coords_finite"] = bool(np.all(np.isfinite(xyz)))
        metadata["masses_finite"] = bool(np.all(np.isfinite(mass)))
        metadata["all_masses_positive"] = bool(np.all(mass > 0))
        metadata["particle_count_matches_historical"] = bool(
            n == EXPECTED_PARTICLE_COUNT
        )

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

    return xyz, mass, metadata


def spectral_decompose(
    tensor: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    eigenvalues = np.maximum(eigenvalues, 0.0)

    lam0 = float(eigenvalues[0])
    lam1 = float(eigenvalues[1])
    lam2 = float(eigenvalues[2])

    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    if lam0 <= 0.0 or lam1 <= 0.0:
        raise ValueError(
            "Degenerate shape tensor: leading eigenvalues non-positive."
        )

    q = math.sqrt(lam1 / lam0)
    s = math.sqrt(lam2 / lam0)
    return eigenvalues, eigenvectors, q, s


def eigenvalue_gaps(eigenvalues: np.ndarray) -> Tuple[float, float]:
    lam0 = float(eigenvalues[0])
    lam1 = float(eigenvalues[1])
    lam2 = float(eigenvalues[2])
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


def _select_ellipsoid_membership(
    xyz: np.ndarray, axes: np.ndarray, q: float, s: float,
    semi_major: float, center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Select particles inside an ellipsoid without mutating input arrays."""
    if q <= 0 or s <= 0 or semi_major <= 0:
        raise ValueError("Ellipsoid axis ratios and semi-major axis must be positive.")
    origin = np.zeros(3, dtype=np.float64) if center is None else np.asarray(center, dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("center must be a finite three-vector.")
    local = (xyz - origin) @ axes
    radius = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2 / q ** 2 + local[:, 2] ** 2 / s ** 2)
    return radius <= semi_major


def _mask_cycle_detected(mask_history: Dict[bytes, int], current_mask: np.ndarray, iteration: int) -> bool:
    """Detect a non-adjacent mask recurrence within one estimator run."""
    signature = np.ascontiguousarray(current_mask).tobytes()
    return signature in mask_history and mask_history[signature] != iteration - 1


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


def _report_rhalf_factor(R: float, rhalf_kpc: float) -> float:
    """Report the aperture factor as the canonical integer when it is one.

    ``R / rhalf_kpc`` for the canonical 50 x R_half aperture evaluates to
    ``49.99999999999999`` in IEEE-754 double precision (50 * r is not
    exactly representable). Truncating that value with ``int()`` yields 49
    and mis-keys the historical reference lookup in the production gate.
    Normalising here keeps CSV/markdown reporting and downstream keying
    exact, while a genuinely non-integer factor (synthetic/development
    apertures) is passed through unchanged so it is still rejected by the
    gate.
    """
    value = float(R) / float(rhalf_kpc)
    nearest = round(value)
    if math.isclose(value, float(nearest), rel_tol=0.0, abs_tol=1e-9):
        return float(nearest)
    return value



def run_ellipsoidal_estimator(
    xyz: np.ndarray,
    mass: np.ndarray,
    R: float,
    variant: str,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
    min_particles: int = MIN_PARTICLES,
    rhalf_kpc: float = DEFAULT_RHALF_KPC,
    center_tol: float = CENTER_TOL,
) -> Tuple[Dict, List[Dict]]:
    """Run one aperture through one of the three estimators.

    Parameters
    ----------
    xyz, mass : input particle coordinates (kpc) and masses (Msun). Never
        mutated in place.
    R : spherical-equivalent aperture radius (kpc).
    variant : 'A' (legacy, count convergence), 'B' (fixed centre, mask
        convergence) or 'C' (centroid-recentred, mask + centre convergence).
    max_iter, tol, min_particles : shared numerical controls.
    rhalf_kpc : half-mass radius, used only for reporting the aperture factor.
    center_tol : dimensionless centre-stability tolerance for Variant C
        (center_disp / R <= center_tol).

    Returns
    -------
    result : dict with summary scalars for this (aperture, variant).
    rows : list of per-iteration dicts for the iteration table.
    """
    if variant not in ("A", "B", "C"):
        raise ValueError(f"Unknown variant: {variant!r}")
    if not math.isfinite(R) or R <= 0 or not math.isfinite(rhalf_kpc) or rhalf_kpc <= 0:
        raise ValueError("R and rhalf_kpc must be finite positive values.")
    if max_iter < 1 or min_particles < 1:
        raise ValueError("max_iter and min_particles must be positive.")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or mass.ndim != 1 or len(xyz) != len(mass):
        raise ValueError("xyz must have shape (N, 3) and mass shape (N,).")
    if len(xyz) == 0 or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(mass)) or np.any(mass <= 0):
        raise ValueError("Inputs must be non-empty and finite, with positive masses.")

    n_total = int(xyz.shape[0])
    total_mass = float(np.sum(mass, dtype=np.float64))

    rows: List[Dict] = []
    seen_masks: Dict[bytes, int] = {}

    q, s = 1.0, 1.0
    axes = np.eye(3)
    prev_axes: Optional[np.ndarray] = None

    # Centre handling. `last_centroid` tracks the weighted centroid of the
    # most recently selected set for ALL variants (used for summary reporting).
    # For Variant C, `center` is the explicit iterated centre fed into the
    # next iteration's relative-coordinate calculation. For A/B, selection
    # stays centred on the catalog position (origin); the centroid is used
    # only for the covariance tensor.
    center = np.zeros(3, dtype=np.float64)
    prev_center: Optional[np.ndarray] = None
    last_centroid = np.zeros(3, dtype=np.float64)

    selected = _initial_selection_mask(xyz, R)
    if int(np.count_nonzero(selected)) < min_particles:
        raise ValueError(
            f"Insufficient particles in initial aperture R={R:.6f} kpc."
        )

    previous_n = -1  # matches cell 13: first loop iteration cannot converge
    converged = False
    converged_at: Optional[int] = None
    cycle_detected = False
    cycle_detected_at: Optional[int] = None
    stopped = False
    stopped_cycle = False

    # Terminal-iteration diagnostics (captured at the last iteration).
    last_delta = float("nan")
    last_mask_equal = None
    last_n_sel = int(np.count_nonzero(selected))
    last_previous_n = previous_n
    last_center_disp = float("nan")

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
        stopped_now: bool,
        stopped_cycle_now: bool,
    ) -> None:
        gap01, gap12 = eigenvalue_gaps(eigenvalues)
        orient = orientation_stability(prev_axes_mat, axes_mat)
        rows.append(
            {
                "variant": variant,
                "rhalf_factor": _report_rhalf_factor(R, rhalf_kpc),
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
                "subspace_projector_change": orient[
                    "subspace_projector_change"
                ],
                "stopped": bool(stopped_now),
                "stopped_cycle": bool(stopped_cycle_now),
            }
        )

    # --- Iteration 0: initial spherical selection (q = s = 1). -----------
    init_centre = _weighted_centroid(xyz[selected], mass[selected])
    last_centroid = init_centre.copy()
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
        stopped_now=False,
        stopped_cycle_now=False,
    )

    prev_mask = selected.copy()
    seen_masks[np.ascontiguousarray(selected).tobytes()] = 0

    # --- Iterative refinement -------------------------------------------
    terminal_iteration = 0
    for iteration in range(1, max_iter + 1):
        terminal_iteration = iteration
        a = R / (q * s) ** (1.0 / 3.0)
        selected = _select_ellipsoid_membership(
            xyz, axes, q, s, a, center if variant == "C" else None
        )

        n_sel = int(np.count_nonzero(selected))
        if n_sel < min_particles:
            raise ValueError(
                f"Too few particles during iteration {iteration} (n={n_sel})."
            )

        x = xyz[selected]
        m = mass[selected]
        centre = _weighted_centroid(x, m)
        last_centroid = centre.copy()

        if variant == "C":
            centre_disp = float(np.linalg.norm(centre - center))
            center = centre  # feed forward into next iteration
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

        # Terminal-iteration diagnostics.
        last_delta = delta
        last_n_sel = n_sel
        last_previous_n = previous_n
        last_center_disp = centre_disp

        mask_equal = np.array_equal(selected, prev_mask)
        last_mask_equal = bool(mask_equal)
        jaccard, entering, leaving, change_fraction = _mask_diagnostics(
            prev_mask, selected
        )

        # Persistent cycle detection: non-adjacent recurrence of a mask.
        mask_bytes = np.ascontiguousarray(selected).tobytes()
        non_adjacent_recurrence = _mask_cycle_detected(seen_masks, selected, iteration)
        if non_adjacent_recurrence and not cycle_detected:
            cycle_detected = True
            cycle_detected_at = iteration
        # Once set, cycle_detected is never erased.

        # --- Stopping conditions (variant-specific) ---------------------
        stopped_now = False
        stopped_cycle_now = False

        if variant == "A":
            # Historical stopping rule: axis-ratio stability AND count
            # equality. Cycle diagnostics do NOT alter this rule.
            axis_ratio_ok = delta < tol
            count_stable_ok = n_sel == previous_n
            if axis_ratio_ok and count_stable_ok:
                converged = True
                stopped_now = True
                converged_at = iteration
        elif variant == "B":
            axis_ratio_ok = delta < tol
            membership_ok = bool(mask_equal)
            if axis_ratio_ok and membership_ok:
                converged = True
                stopped_now = True
                converged_at = iteration
        elif variant == "C":
            axis_ratio_ok = delta < tol
            membership_ok = bool(mask_equal)
            if not math.isnan(centre_disp):
                center_ok = (centre_disp / R) <= center_tol
            else:
                center_ok = False
            if axis_ratio_ok and membership_ok and center_ok:
                converged = True
                stopped_now = True
                converged_at = iteration

        # Cycle-based termination for B and C only.
        if cycle_detected and variant in ("B", "C") and not stopped_now:
            stopped_cycle_now = True
            stopped_now = True
            converged = False

        # Update q, s, axes to the TERMINAL iteration values BEFORE any
        # break, so the final summary reports the values computed in the
        # terminal iteration (not the preceding one).
        q, s = q_new, s_new
        axes = eigenvectors

        _record_row(
            iteration=iteration,
            q_val=q_new,
            s_val=s_new,
            mask=selected,
            centre=center if variant == "C" else centre,
            centre_disp=centre_disp,
            delta=delta,
            mask_equal=last_mask_equal,
            jaccard=jaccard,
            entering=entering,
            leaving=leaving,
            change_fraction=change_fraction,
            eigenvalues=eigenvalues,
            axes_mat=eigenvectors,
            prev_axes_mat=prev_axes,
            stopped_now=stopped_now,
            stopped_cycle_now=stopped_cycle_now,
        )

        if stopped_now:
            stopped = True
            stopped_cycle = stopped_cycle_now
            break

        # Advance state for the next pass.
        prev_axes = eigenvectors
        prev_mask = selected.copy()
        previous_n = n_sel
        seen_masks[mask_bytes] = iteration

    # ------------------------------------------------------------------
    # Convergence-semantics fields (distinct, variant-aware).
    # ------------------------------------------------------------------
    axis_ratio_converged = bool(not math.isnan(last_delta) and last_delta < tol)
    count_stable_converged = bool(last_n_sel == last_previous_n)

    if variant == "A":
        # Preserve the historical count-based stopping rule. Do NOT claim
        # membership convergence; represent as unknown (None).
        membership_converged = None
        center_converged = None
        overall_converged = bool(converged and not stopped_cycle)
    elif variant == "B":
        membership_converged = last_mask_equal
        center_converged = None
        overall_converged = bool(converged and not stopped_cycle)
    else:  # variant == "C"
        if not math.isnan(last_center_disp):
            center_converged = bool(
                (last_center_disp / R) <= center_tol
            )
        else:
            center_converged = None
        membership_converged = last_mask_equal
        overall_converged = bool(converged and not stopped_cycle)

    final_centre = last_centroid
    result = {
        "variant": variant,
        "rhalf_factor": _report_rhalf_factor(R, rhalf_kpc),
        "R_kpc": R,
        "N": last_n_sel,
        "b_a": float(q),
        "c_a": float(s),
        "centroid_offset_kpc": float(np.linalg.norm(final_centre)),
        "iterations": int(terminal_iteration),
        "axis_ratio_converged": axis_ratio_converged,
        "count_stable_converged": count_stable_converged,
        "membership_converged": membership_converged,
        "center_converged": center_converged,
        "cycle_detected": bool(cycle_detected),
        "converged": bool(overall_converged),
        "converged_at": converged_at,
        "cycle_detected_at": cycle_detected_at,
        "final_q": float(q),
        "final_s": float(s),
        "mass_Msun": float(np.sum(mass[selected], dtype=np.float64)),
        "total_input_mass_Msun": total_mass,
        "input_particle_count": n_total,
    }
    return result, rows



def check_variant_a_gate(
    a_results: List[Dict],
) -> Tuple[bool, List[Dict]]:
    """Mandatory Variant A reproduction gate.

    Compares Variant A outputs against the historical cell-13 reference.
    Requires:
      - exact particle count (N) match,
      - exact iteration count match,
      - b/a and c/a within GATE_TOL (1e-6) of the six-decimal reference.

    Aperture identity is validated positionally against APERTURE_FACTORS
    with an ``isclose`` tolerance, then keyed by the canonical integer
    factor. The historical ``int(rhalf_factor)`` keying was unsafe: for the
    50 x R_half aperture the double-precision ratio is 49.99999999999999
    and truncation produced 49, which has no reference entry and failed the
    production gate spuriously.

    Returns (gate_passed, mismatch_reports). If gate_passed is False, B and C
    must NOT be executed.
    """
    mismatch_reports: List[Dict] = []
    factors = [row.get("rhalf_factor", None) for row in a_results]
    factors_match = (
        len(factors) == len(APERTURE_FACTORS)
        and all(
            value is not None
            and math.isfinite(float(value))
            and math.isclose(float(value), float(expected), rel_tol=0.0, abs_tol=1e-9)
            for value, expected in zip(factors, APERTURE_FACTORS)
        )
    )
    if not factors_match:
        mismatch_reports.append({
            "error": "Variant A gate requires exactly the canonical aperture factors in order.",
            "got": factors, "expected": list(APERTURE_FACTORS),
        })
    for expected_factor, result in zip(APERTURE_FACTORS, a_results):
        if result.get("variant") != "A":
            mismatch_reports.append({"rhalf_factor": result.get("rhalf_factor"), "error": "non-Variant-A result"})
            continue
        factor = expected_factor
        raw_factor = result.get("rhalf_factor")
        if raw_factor is None or not math.isfinite(float(raw_factor)) or not math.isclose(
            float(raw_factor), float(factor), rel_tol=0.0, abs_tol=1e-9
        ):
            mismatch_reports.append(
                {
                    "rhalf_factor": raw_factor,
                    "error": f"aperture factor does not match canonical factor {factor} positionally",
                }
            )
            continue
        ref = HISTORICAL_REFERENCE.get(factor)
        if ref is None:
            mismatch_reports.append(
                {
                    "rhalf_factor": factor,
                    "error": "no historical reference for this aperture",
                }
            )
            continue

        mismatches: List[str] = []
        expected_radius = factor * DEFAULT_RHALF_KPC
        actual_radius = float(result.get("R_kpc", float("nan")))
        if not math.isfinite(actual_radius) or not math.isclose(actual_radius, expected_radius, rel_tol=0.0, abs_tol=1e-10):
            mismatches.append(
                f"R_kpc: got {actual_radius}, expected {expected_radius:.12f}"
            )
        if not math.isfinite(float(result.get("b_a", float("nan")))) or not math.isfinite(float(result.get("c_a", float("nan")))):
            mismatches.append("axis ratios must be finite")
        if int(result["N"]) != int(ref["N"]):
            mismatches.append(
                f"N: got {result['N']}, expected {ref['N']}"
            )
        if int(result["iterations"]) != int(ref["iterations"]):
            mismatches.append(
                f"iterations: got {result['iterations']}, expected {ref['iterations']}"
            )
        b_diff = abs(float(result["b_a"]) - float(ref["b_a"]))
        if b_diff > GATE_TOL:
            mismatches.append(
                f"b_a: got {result['b_a']:.6f}, expected {ref['b_a']:.4f} "
                f"(diff {b_diff:.2e} > {GATE_TOL})"
            )
        c_diff = abs(float(result["c_a"]) - float(ref["c_a"]))
        if c_diff > GATE_TOL:
            mismatches.append(
                f"c_a: got {result['c_a']:.6f}, expected {ref['c_a']:.4f} "
                f"(diff {c_diff:.2e} > {GATE_TOL})"
            )

        if mismatches:
            mismatch_reports.append(
                {
                    "rhalf_factor": factor,
                    "R_kpc": result["R_kpc"],
                    "got": {
                        "N": int(result["N"]),
                        "b_a": float(result["b_a"]),
                        "c_a": float(result["c_a"]),
                        "iterations": int(result["iterations"]),
                    },
                    "expected": ref,
                    "mismatches": mismatches,
                }
            )

    gate_passed = len(mismatch_reports) == 0
    return gate_passed, mismatch_reports


def run_all_apertures(
    xyz: np.ndarray,
    mass: np.ndarray,
    rhalf_kpc: float = DEFAULT_RHALF_KPC,
    aperture_factors: Optional[List[int]] = None,
    run_gate: bool = True,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Run all three variants across all six apertures.

    If run_gate is True, Variant A is executed first for all apertures and
    compared to the historical reference. B and C are executed ONLY if the
    gate passes for every aperture.

    Returns (summary_rows, iteration_rows, gate_info).
    gate_info contains {"gate_passed": bool, "mismatch_reports": list,
    "historical_reference": dict, "gate_tol": float}.
    """
    if aperture_factors is None:
        aperture_factors = list(APERTURE_FACTORS)
    aperture_factors = list(aperture_factors)
    if any(not isinstance(value, (int, np.integer)) or value <= 0 for value in aperture_factors):
        raise ValueError("aperture_factors must contain unique positive integers.")
    if len(set(aperture_factors)) != len(aperture_factors):
        raise ValueError("aperture_factors must not contain duplicates.")
    if not math.isfinite(rhalf_kpc) or rhalf_kpc <= 0:
        raise ValueError("rhalf_kpc must be a finite positive value.")
    if run_gate:
        if not math.isclose(rhalf_kpc, DEFAULT_RHALF_KPC, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Production gate requires canonical Rhalf={DEFAULT_RHALF_KPC:.15f} kpc; got {rhalf_kpc:.15f}.")
        if aperture_factors != APERTURE_FACTORS:
            raise ValueError(f"Production gate requires exactly {APERTURE_FACTORS}; got {aperture_factors}.")

    gate_info = {
        "gate_passed": None, "mismatch_reports": [],
        "historical_reference": HISTORICAL_REFERENCE, "gate_tol": GATE_TOL,
        "historical_source": "Untitled.ipynb cell 13", "run_gate": bool(run_gate),
        "rhalf_kpc": float(rhalf_kpc), "aperture_factors": aperture_factors,
    }
    summary_rows: List[Dict] = []
    iteration_rows: List[Dict] = []

    if run_gate:
        a_results, a_rows = [], []
        for factor in aperture_factors:
            result, rows = run_ellipsoidal_estimator(
                xyz=xyz, mass=mass, R=factor * rhalf_kpc,
                variant="A", rhalf_kpc=rhalf_kpc,
            )
            a_results.append(result)
            a_rows.extend(rows)
        gate_passed, mismatch_reports = check_variant_a_gate(a_results)
        gate_info["gate_passed"] = gate_passed
        gate_info["mismatch_reports"] = mismatch_reports
        summary_rows.extend(a_results)
        iteration_rows.extend(a_rows)
        if not gate_passed:
            return summary_rows, iteration_rows, gate_info
        variants = ("B", "C")
    else:
        # Explicit synthetic/development mode: no production gate is evaluated.
        variants = ("A", "B", "C")

    for factor in aperture_factors:
        for variant in variants:
            result, rows = run_ellipsoidal_estimator(
                xyz=xyz, mass=mass, R=factor * rhalf_kpc,
                variant=variant, rhalf_kpc=rhalf_kpc,
            )
            summary_rows.append(result)
            iteration_rows.extend(rows)
    return summary_rows, iteration_rows, gate_info


def _nan_to_str(value) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(float(value)):
            return ""
    except (TypeError, ValueError):
        # Non-numeric values (variant labels such as "A", plain strings)
        # must fall through to their string form instead of raising.
        pass
    return f"{value}"


def _bool_to_str(value) -> str:
    if value is None:
        return "None"
    return str(bool(value))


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
        "count_stable_converged",
        "membership_converged",
        "center_converged",
        "cycle_detected",
        "converged",
        "converged_at",
        "final_q",
        "final_s",
        "mass_Msun",
    ]
    path = output_dir / "ellipsoidal_comparison_summary.csv"
    with open(path, "w", newline="") as fh:
        fh.write(",".join(columns) + "\n")
        for row in summary_rows:
            vals = []
            for col in columns:
                v = row.get(col, "")
                if col in (
                    "axis_ratio_converged",
                    "count_stable_converged",
                    "membership_converged",
                    "center_converged",
                    "cycle_detected",
                    "converged",
                ):
                    vals.append(_bool_to_str(v))
                else:
                    vals.append(_nan_to_str(v))
            fh.write(",".join(vals) + "\n")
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
        "stopped",
        "stopped_cycle",
    ]
    path = output_dir / "ellipsoidal_comparison_iterations.csv"
    with open(path, "w", newline="") as fh:
        fh.write(",".join(columns) + "\n")
        for row in iteration_rows:
            vals = []
            for col in columns:
                v = row.get(col, "")
                if col in ("mask_equal", "stopped", "stopped_cycle"):
                    vals.append(_bool_to_str(v))
                else:
                    vals.append(_nan_to_str(v))
            fh.write(",".join(vals) + "\n")
    return path


def write_gate_report(
    gate_info: Dict, output_dir: Path
) -> Optional[Path]:
    """Write a standalone gate diagnostic artifact (always written)."""
    path = output_dir / "ellipsoidal_comparison_gate.json"
    payload = {
        "gate_passed": gate_info.get("gate_passed"),
        "gate_tol": gate_info.get("gate_tol"),
        "historical_source": gate_info.get("historical_source"),
        "historical_reference": gate_info.get("historical_reference"),
        "mismatch_reports": gate_info.get("mismatch_reports", []),
        "gate_evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return path


def write_metadata_json(
    metadata: Dict,
    aperture_factors: List[int],
    gate_info: Dict,
    output_dir: Path,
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
        "expected_particle_count": EXPECTED_PARTICLE_COUNT,
        "particle_count_matches_historical": metadata.get(
            "particle_count_matches_historical"
        ),
        "total_mass_msun": metadata.get("total_mass_msun"),
        "expected_total_mass_msun": EXPECTED_TOTAL_MASS_MSUN,
        "total_mass_rel_error": metadata.get("total_mass_rel_error"),
        "total_mass_within_tol": metadata.get("total_mass_within_tol"),
        "total_mass_rel_tol": TOTAL_MASS_REL_TOL,
        "rhalf_kpc": gate_info.get("rhalf_kpc", DEFAULT_RHALF_KPC),
        "aperture_factors": gate_info.get("aperture_factors", aperture_factors),
        "run_gate": gate_info.get("run_gate"),
        "TOL": TOL,
        "MAX_ITER": MAX_ITER,
        "MIN_PARTICLES": MIN_PARTICLES,
        "CENTER_TOL": CENTER_TOL,
        "degeneracy_gap_tol": DEGENERACY_GAP_TOL,
        "gate_tol": GATE_TOL,
        "gate_passed": gate_info.get("gate_passed"),
        "gate_mismatch_count": len(gate_info.get("mismatch_reports", [])),
        "historical_source": gate_info.get("historical_source"),
        "variants": {
            "A": "Legacy baseline: catalog-centred selection; convergence on "
                 "axis-ratio stability AND particle-count equality (cell 13). "
                 "Membership convergence is NOT claimed (None).",
            "B": "Fixed-centre + membership convergence: catalog-centred "
                 "selection; convergence on axis-ratio stability AND Boolean "
                 "mask equality.",
            "C": "Centroid-recentred + membership convergence: ellipsoid "
                 "re-centred on selected-particle centroid each iteration; "
                 "convergence on axis-ratio stability AND Boolean mask "
                 "equality AND centre stability (center_disp / R <= "
                 f"{CENTER_TOL}).",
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
    gate_info: Dict,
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
    lines.append("## Input provenance")
    lines.append(f"- Input file: {metadata.get('input_path')}")
    lines.append(f"- SHA-256: {metadata.get('sha256')}")
    lines.append(f"- Checked at (UTC): {metadata.get('checked_at_utc')}")
    lines.append(f"- Coordinate dataset shape: {metadata.get('coord_shape')}")
    lines.append(f"- Mass dataset shape: {metadata.get('mass_shape')}")
    lines.append(f"- Particle count: {metadata.get('particle_count')}")
    particle_count = metadata.get("particle_count")
    count_enforced = metadata.get("particle_count_matches_historical")
    total_mass_msun = metadata.get("total_mass_msun")
    total_mass_rel_error = metadata.get("total_mass_rel_error")
    total_mass_within_tol = metadata.get("total_mass_within_tol")
    lines.append(
        f"- Expected particle count: {EXPECTED_PARTICLE_COUNT} "
        f"(contract enforced: {count_enforced})"
    )
    lines.append(f"- Total stellar mass: {total_mass_msun:.6e} Msun")
    lines.append(
        f"- Expected total mass: {EXPECTED_TOTAL_MASS_MSUN:.6e} Msun "
        f"(rel. error {total_mass_rel_error:.3e}, "
        f"within tol {total_mass_within_tol})"
    )
    lines.append(f"- Half-mass radius: {DEFAULT_RHALF_KPC} kpc")
    lines.append(f"- Aperture factors (x Rhalf): {APERTURE_FACTORS}")
    lines.append(f"- TOL={TOL}, MAX_ITER={MAX_ITER}, MIN_PARTICLES={MIN_PARTICLES}")
    lines.append(f"- Centre-stability tolerance (Variant C): {CENTER_TOL}")
    lines.append(f"- Gate tolerance (b/a, c/a): {GATE_TOL}")
    lines.append("")
    lines.append("## Variant A reproduction gate")
    lines.append("")
    gate_passed = gate_info.get("gate_passed")
    gate_tol = gate_info.get("gate_tol")
    mismatch_count = len(gate_info.get("mismatch_reports", []))
    lines.append(f"- Gate passed: {gate_passed}")
    lines.append(f"- Gate tolerance: {gate_tol}")
    lines.append(f"- Mismatches: {mismatch_count}")
    if gate_info.get("mismatch_reports"):
        lines.append("")
        lines.append("### Mismatch details")
        for m in gate_info.get("mismatch_reports", []):
            lines.append(f"- Aperture {m.get('rhalf_factor')} x Rhalf:")
            for mm in m.get("mismatches", []):
                lines.append(f"  - {mm}")
    lines.append("")
    lines.append("## Variants")
    lines.append("")
    lines.append(
        "- **A - Legacy baseline**: catalog-centred selection; convergence on "
        "axis-ratio stability AND particle-count equality (cell 13). Membership "
        "convergence is NOT claimed (None)."
    )
    lines.append(
        "- **B - Fixed-centre + membership convergence**: same centering as "
        "A; convergence on axis-ratio stability AND Boolean mask equality."
    )
    lines.append(
        "- **C - Centroid-recentred + membership convergence**: ellipsoid "
        "re-centred on selected-particle centroid each iteration; convergence "
        "on axis-ratio stability AND Boolean mask equality AND centre "
        "stability."
    )
    lines.append("")
    lines.append("## Summary (six apertures x three variants = 18 rows)")
    lines.append("")
    lines.append(
        "| Variant | Rhalf factor | N | b/a | c/a | Centroid offset (kpc) | Iters | "
        "Axis-ratio conv. | Count stable | Membership conv. | Center conv. | "
        "Converged | Cycle |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for row in summary_rows:
        lines.append(
            f"| {row['variant']} | {row['rhalf_factor']} | {row['N']:,} | "
            f"{row['b_a']:.4f} | {row['c_a']:.4f} | "
            f"{row['centroid_offset_kpc']:.4f} | {row['iterations']} | "
            f"{_bool_to_str(row['axis_ratio_converged'])} | "
            f"{_bool_to_str(row['count_stable_converged'])} | "
            f"{_bool_to_str(row['membership_converged'])} | "
            f"{_bool_to_str(row['center_converged'])} | "
            f"{_bool_to_str(row['converged'])} | "
            f"{_bool_to_str(row['cycle_detected'])} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append(
        "- Variant A reproduces the historical cell-13 stopping rule (count "
        "equality). It is the legacy reference. The Variant A reproduction "
        "gate must pass before Variants B or C are executed."
    )
    lines.append(
        "- Variants B and C replace count equality with exact Boolean mask "
        "equality; equal particle counts do not imply identical membership."
    )
    lines.append(
        "- Variant C recentres the ellipsoid on the iterated mass-weighted "
        "centroid each iteration; the original coordinate array is never "
        "mutated in place. Centre stability requires center_disp / R <= TOL."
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
    lines.append("- ellipsoidal_comparison_gate.json")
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

    # Load + validate input (read-only). This enforces the canonical
    # particle-count contract before any estimation runs.
    xyz, mass, metadata = load_and_validate_input(input_path)

    # Run all variants x all apertures, with the Variant A gate first.
    summary_rows, iteration_rows, gate_info = run_all_apertures(
        xyz=xyz,
        mass=mass,
        rhalf_kpc=args.rhalf_kpc,
        aperture_factors=aperture_factors,
        run_gate=True,
    )

    # Write outputs (gate report and metadata are always written).
    write_summary_csv(summary_rows, output_dir)
    write_iterations_csv(iteration_rows, output_dir)
    write_gate_report(gate_info, output_dir)
    write_metadata_json(metadata, aperture_factors, gate_info, output_dir)
    write_report(summary_rows, iteration_rows, metadata, gate_info, output_dir)

    print(f"Wrote {len(summary_rows)} summary rows to {output_dir}")
    print(f"Wrote {len(iteration_rows)} iteration rows to {output_dir}")
    print(f"Variant A gate passed: {gate_info.get('gate_passed')}")
    if not gate_info.get("gate_passed"):
        print("VARIANT A GATE FAILED: Variants B and C were NOT executed.")
        print(f"Gate report: {output_dir / 'ellipsoidal_comparison_gate.json'}")
        return 1
    print(f"Metadata: {output_dir / 'ellipsoidal_comparison_metadata.json'}")
    print(f"Report: {output_dir / 'ellipsoidal_comparison_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
