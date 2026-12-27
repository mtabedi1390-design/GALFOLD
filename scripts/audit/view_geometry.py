"""Independent reconstruction of the O1-O5 view geometry.

This module exists to check ``galfold.cohort_contract.view_contract()`` without
importing it. Every quantity is rebuilt from the documented source definitions:

* observer directions from the published TSA DR1/DR2 angle table (Baes et al. 2024,
  A&A 683 A181, Table 1), polar angle from +z, azimuth from +x toward +y;
* ``camera_forward = -v_obs`` (the repository's documented convention);
* the in-plane reference-axis rule used by the acquisition code, restated here so the
  same rule is applied twice, independently;
* the image-plane operator that maps a projected map to the delivered DR2 FITS plane,
  which is established empirically and is *not* transcribed from any prose summary.

The distinction the audit must preserve:

``mathematical validity``
    the basis is orthonormal, has determinant +1, inverts correctly and reproduces the
    documented pairwise geometry.
``simulation-contract validity``
    the construction follows the documented convention and the empirically established
    image-plane operator, and reproduces the delivered maps on held-out galaxies.
``physical camera verification``
    external evidence that the delivered image plane corresponds to the physical
    observer's sky. Nothing here establishes that; the handedness of the FITS plane
    relative to the physical sky, the depth sign and the absolute roll of the renderer
    are not documented, and the label space is non-identifiable.

Run ``python scripts/audit/view_geometry.py --out <dir>`` to write the audit artefacts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: published observer angles, Baes et al. (2024) A&A 683 A181 section 2.4.3 / Table 1.
#: DR2 (Baes et al. 2026, section 2.2.3) keeps the DR1 directions.
VIEW_ANGLES_DEG: Dict[str, Tuple[float, float]] = {
    "O1": (60.279459, 99.800435),
    "O2": (98.997076, -19.706009),
    "O3": (109.839470, -146.239796),
    "O4": (30.457794, -94.086488),
    "O5": (149.542206, 85.913512),
}
VIEWS: Tuple[str, ...] = tuple(VIEW_ANGLES_DEG)

#: DR2 sampling (documented): 80 kpc full extent at 100 pc/pixel -> 800 pixels.
FOV_KPC = 80.0
PIXEL_KPC = 0.1
NPIX = 800

#: the reference axis rule used by the acquisition/orchestration code. It is a
#: convention: it fixes the in-plane reference, not a physical camera axis.
REF_Z_THRESHOLD = 0.9

#: the image-plane operator between the documented projection and the delivered DR2
#: FITS plane, established empirically (see `docs/COHORT128_VIEW_DOMAIN_RESULT.md`).
#: It is a horizontal reflection, i.e. an element of O(2) with determinant -1.
EFFECTIVE_OPERATOR = np.array([[-1.0, 0.0], [0.0, 1.0]])

#: the legacy per-view labels from the Phase-1 in-plane fit. They are recorded, not used:
#: the label space is non-identifiable and these values were produced in a different
#: image-frame convention (see `equivalence_counts`).
PHASE1_LABELS = {
    "O1": {"roll_deg": 275.0, "parity_flip": True, "depth_sign": 1.0},
    "O2": {"roll_deg": 273.0, "parity_flip": True, "depth_sign": 1.0},
    "O3": {"roll_deg": 117.0, "parity_flip": True, "depth_sign": 1.0},
    "O4": {"roll_deg": 183.0, "parity_flip": False, "depth_sign": -1.0},
    "O5": {"roll_deg": 93.0, "parity_flip": True, "depth_sign": 1.0},
}

SOURCES = {
    "angles": ("Baes et al. (2024) A&A 683 A181, Table 1 (TSA DR1); TSA DR2 keeps the "
               "DR1 directions (Baes et al. 2026, section 2.2.3)"),
    "forward": "docs/CAMERA_FRAME_CONTRACT.md section 2; r2 camera contract v4: camera_forward = -v_obs",
    "reference_axis": ("repository convention in scripts/audit/r2_stage3_orchestrator.py:basis "
                       "and scripts/audit/cohort128_reacquire.py: ref = +z unless |n_z| >= 0.9, "
                       "then +y; x = normalise(ref x n); y = n x x"),
    "effective_operator": ("established empirically by the documented projection comparison "
                           "(corr_xmirror >= 0.9999, mass ratio 1.0000 on 12 cohort galaxies x "
                           "5 views) and re-verified held-out in this mission"),
    "fov": "TSA DR2 (Baes et al. 2026): 80 kpc full extent, 100 pc pixels",
}


# ------------------------------------------------------------------ geometry core
def observer_direction(theta_deg: float, phi_deg: float) -> np.ndarray:
    """Unit vector from the volume centre toward the observer (documented convention)."""
    theta, phi = math.radians(theta_deg), math.radians(phi_deg)
    return np.array([math.sin(theta) * math.cos(phi),
                     math.sin(theta) * math.sin(phi),
                     math.cos(theta)], dtype=float)


def camera_forward(view: str) -> np.ndarray:
    """``camera_forward = -v_obs``: the axis along which the observer looks."""
    if view not in VIEW_ANGLES_DEG:
        raise KeyError(f"unknown view {view!r}")
    return -observer_direction(*VIEW_ANGLES_DEG[view])


def frame_from_forward(forward: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed in-plane axes ``(x, y)`` for a viewing direction.

    Documented rule: pick the reference axis ``+z``, or ``+y`` when the viewing
    direction is within ``arccos(0.9)`` of ``+z``; then ``x = ref x n`` and ``y = n x x``.
    The rule is a convention and is recorded as such.
    """
    n = np.asarray(forward, dtype=float)
    norm = np.linalg.norm(n)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("invalid viewing direction")
    n = n / norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < REF_Z_THRESHOLD else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    return x, y, n


def basis_matrix(view: str) -> np.ndarray:
    """3x3 matrix whose **rows** are ``x``, ``y`` and ``camera_forward``.

    A point is expressed in camera coordinates as ``X_cam = X_rel @ B.T``; the inverse is
    ``X_rel = X_cam @ B``. Because ``(x, y, n)`` is right-handed by construction the
    determinant is +1.
    """
    x, y, n = frame_from_forward(camera_forward(view))
    return np.vstack([x, y, n])


def to_camera(points_rel_kpc: np.ndarray, view: str) -> np.ndarray:
    """Simulation-relative kpc -> camera coordinates ``(x_img, y_img, depth)``."""
    return np.asarray(points_rel_kpc, dtype=float) @ basis_matrix(view).T


def from_camera(camera_points: np.ndarray, view: str) -> np.ndarray:
    """Inverse of :func:`to_camera`."""
    return np.asarray(camera_points, dtype=float) @ basis_matrix(view)


def pixel_coordinates(points_rel_kpc: np.ndarray, view: str,
                      npix: int = NPIX, pixel_kpc: float = PIXEL_KPC) -> np.ndarray:
    """Continuous pixel coordinates ``(col, row)`` in the *documented projection frame*.

    ``col`` increases along camera ``x``, ``row`` increases along camera ``y``, and the
    origin is the cube centre, matching the acquisition CIC deposition to within a
    half-pixel offset. The delivered DR2 FITS array is this frame after the effective
    image-plane operator (:data:`EFFECTIVE_OPERATOR`).
    """
    camera = to_camera(points_rel_kpc, view)
    col = camera[:, 0] / pixel_kpc + npix / 2.0 - 0.5
    row = camera[:, 1] / pixel_kpc + npix / 2.0 - 0.5
    return np.column_stack([col, row])


def operator_2d(axis_swap: bool = False, parity: int = 1, roll_deg: float = 0.0) -> np.ndarray:
    """The Phase-1 hypothesis family as a 2x2 matrix acting on ``(x, y)``.

    The composition is the one implemented by the calibration code: transpose the image
    (``axis_swap``), then reflect horizontally (``parity = -1``), then rotate the image
    content counter-clockwise by ``roll_deg``. Expressed as a coordinate map this is
    ``(x, y) -> R(roll) @ diag(parity, 1) @ T(x, y)`` with ``T`` the transpose.
    """
    theta = math.radians(roll_deg)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]])
    transpose = np.array([[0.0, 1.0], [1.0, 0.0]]) if axis_swap else np.eye(2)
    mirror = np.diag([float(parity), 1.0])
    return rotation @ mirror @ transpose


def equivalence_counts(roll_step_deg: float = 5.0) -> Dict[str, int]:
    """How many distinct image-plane operators the label space really contains.

    ``2`` axis labels x ``2`` parity labels x ``360/step`` rolls are enumerated and grouped
    by their realised matrix. Up to an overall sign the matrix count is smaller, because
    reflecting the image plane is degenerate with reversing the line of sight.
    """
    if roll_step_deg <= 0 or 360 % roll_step_deg:
        raise ValueError("roll step must divide 360")
    labels = 0
    signed = set()
    unsigned = set()
    for axis in (False, True):
        for parity in (-1, 1):
            for step in range(int(360 / roll_step_deg)):
                roll = step * roll_step_deg
                matrix = np.round(operator_2d(axis, parity, roll), 9)
                labels += 1
                signed.add(tuple(matrix.ravel()))
                unsigned.add(tuple(np.round(matrix if parity > 0 else -matrix, 9).ravel()))
    return {"labels": labels,
            "distinct_matrices": len(signed),
            "distinct_matrices_up_to_sign": len(unsigned),
            "roll_step_deg": int(roll_step_deg)}


# ------------------------------------------------------------------------ audit
DIHEDRAL = tuple(np.array(m, dtype=float) for m in (
    [[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
    [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]]))


def _orbit_count(matrices, generators_apply) -> int:
    def key(matrix):
        return tuple(np.round(matrix, 9).ravel())

    remaining = {key(m) for m in matrices}
    orbits = 0
    while remaining:
        seed = np.array(next(iter(remaining))).reshape(2, 2)
        orbit = {key(m) for m in generators_apply(seed)} & remaining
        remaining -= orbit
        orbits += 1
    return orbits


def label_folds(roll_step_deg: float = 5.0) -> Dict[str, object]:
    """How many distinct operations the 288 parameter labels really describe.

    Exact equality gives 144 (each operation carries two labels). Folding an operation with
    its contrast inversion (the 180 degree image rotation ``-M``) gives 72; folding by the
    symmetries of the pixel grid (``M -> A M B`` for A, B in D4) gives 10. The committed
    stage-3b file reports 38 "up to sign", which none of these folds reproduces; the
    difference is a producer-internal bookkeeping rule, not a disagreement about the images,
    and every fold leaves the labels non-identifiable.
    """
    labels = [(axis, parity, roll) for axis in (False, True) for parity in (1, -1)
              for roll in np.arange(0.0, 360.0, roll_step_deg)]
    matrices = [operator_2d(*label) for label in labels]
    exact = len({tuple(np.round(m, 9).ravel()) for m in matrices})
    up_to_sign = _orbit_count(matrices, lambda m: (m, -m))
    dihedral = _orbit_count(matrices, lambda m: [a @ m @ b for a in DIHEDRAL for b in DIHEDRAL])
    return {
        "labels": len(labels),
        "distinct_matrices_exact": exact,
        "distinct_up_to_contrast_inversion": up_to_sign,
        "orbits_under_pixel_grid_symmetry": dihedral,
        "committed_stage3b_unique_effective_images": 144,
        "committed_stage3b_unique_matrices_up_to_sign": 38,
        "reconciliation": (
            "the exact count reproduces the committed 144 images; the committed 38 uses a "
            "coarser folding rule that is not in this repository and cannot be reproduced by "
            "any of the natural folds enumerated here, which is disclosed rather than adopted"),
        "conclusion": "no individual roll, parity or axis label is identifiable from an image",
    }


def _det(matrix: np.ndarray) -> float:
    return float(np.linalg.det(matrix))


def orthogonal_deviation(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(matrix @ matrix.T - np.eye(matrix.shape[0]))))


def audit_bases() -> Dict[str, object]:
    """Full mathematical audit of the five bases plus the cross-view relations."""
    views: Dict[str, Dict[str, object]] = {}
    for view in VIEWS:
        basis = basis_matrix(view)
        forward = camera_forward(view)
        observer = observer_direction(*VIEW_ANGLES_DEG[view])
        x, y, n = basis
        inverse_check = np.max(np.abs(basis @ basis.T - np.eye(3)))
        points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                           [-3.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
        round_trip = np.max(np.abs(from_camera(to_camera(points, view), view) - points))
        views[view] = {
            "published_theta_deg": VIEW_ANGLES_DEG[view][0],
            "published_phi_deg": VIEW_ANGLES_DEG[view][1],
            "observer_direction": [round(float(v), 9) for v in observer],
            "camera_forward": [round(float(v), 9) for v in forward],
            "camera_pixel_x": [round(float(v), 9) for v in x],
            "camera_pixel_y": [round(float(v), 9) for v in y],
            "basis_rows_xyz": [[round(float(v), 9) for v in row] for row in basis],
            "row_vector_convention": "rows are (pixel_x, pixel_y, camera_forward); X_cam = X_rel @ B.T",
            "determinant": _det(basis),
            "orthonormality_deviation": orthogonal_deviation(basis),
            "inverse_deviation": float(inverse_check),
            "round_trip_deviation_kpc": float(round_trip),
            "right_handed": bool(np.dot(np.cross(x, y), n) > 0),
            "signed_los_check": float(np.dot(n, forward)),
            "camera_forward_is_minus_observer": float(np.dot(forward, -observer)),
            "pixel_scale_kpc": PIXEL_KPC,
            "fov_kpc": FOV_KPC,
            "npix": NPIX,
            "geometry_verified": False,
        }
    relations = {}
    for first, second in (("O1", "O2"), ("O1", "O3"), ("O2", "O3"), ("O4", "O5"),
                          ("O1", "O4"), ("O2", "O5")):
        a = camera_forward(first)
        b = camera_forward(second)
        relations[f"{first}.{second}"] = {
            "dot": round(float(np.dot(a, b)), 12),
            "angle_deg": round(float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))), 9),
        }
    rotation = basis_matrix("O5") @ basis_matrix("O4").T
    return {"views": views,
            "relations": relations,
            "o4_o5_basis_relation": [[round(float(v), 9) for v in row] for row in rotation],
            "o4_o5_relation_note": ("for camera_forward frames the O5 basis is the O4 basis "
                                    "with pixel x and depth reversed: diag(-1, +1, -1), a 180 deg "
                                    "rotation about pixel y"),
            "effective_operator": [[float(v) for v in row] for row in EFFECTIVE_OPERATOR],
            "effective_operator_determinant": _det(EFFECTIVE_OPERATOR),
            "effective_operator_kind": "image-plane reflection (not a 3D rotation)",
            "label_non_identifiability": equivalence_counts(),
            "phase1_labels_recorded_not_used": PHASE1_LABELS,
            "sources": SOURCES,
            }


def audit_image_plane() -> Dict[str, object]:
    """Where the mirror sits relative to the 3D basis, and what it does not imply."""
    basis = basis_matrix("O1")
    mirror = EFFECTIVE_OPERATOR
    return {
        "documented_projection_frame": "camera coordinates (pixel_x, pixel_y, camera_forward)",
        "delivered_dr2_frame": "documented projection frame composed with the effective operator",
        "effective_operator": [[float(v) for v in row] for row in mirror],
        "effective_operator_det": _det(mirror),
        "applied_by_tensor_pipeline": "exactly once, at ingestion",
        "double_reflection_possible": False,
        "no_double_reflection_reason": (
            "the tensor builder flips the stored array once and no downstream code flips it "
            "again; the reader returns the stored array unchanged"),
        "mirror_is_not_a_3d_basis": True,
        "improper_composition": {
            "statement": ("array index -> camera axes is orientation-reversing: the delivered "
                          "FITS plane is the documented projection composed with a reflection"),
            "det_of_3d_basis": _det(basis),
            "det_of_image_operator": _det(mirror),
        },
        "unresolved": [
            "absolute handedness of the delivered FITS plane relative to the physical sky",
            "depth (near/far) sign: invisible in a scalar mass or emission projection",
            "the renderer's absolute roll about the line of sight is only identified through the "
            "empirical operator, not documented",
            "WCS axis semantics (CTYPE/axis order) are not established in the DR2 headers",
            "the galaxy-centring convention is provisional",
        ],
    }


def compare_with_contract() -> Dict[str, object]:
    """Compare this independent reconstruction against the shipped view contract."""
    import sys

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "src"))
    from galfold import cohort_contract as shipped

    contract = shipped.view_contract()
    out: Dict[str, object] = {"contract_version": getattr(shipped, "VIEW_CONTRACT_VERSION", None),
                              "views": {}}
    for view in VIEWS:
        entry = contract.get(view) or {}
        ours = basis_matrix(view)
        theirs = np.asarray(entry.get("los_unit", [np.nan] * 3), dtype=float)
        differ = {}
        los = camera_forward(view)
        differ["los_matches_camera_forward"] = bool(np.allclose(theirs, los, atol=1e-6))
        differ["los_matches_observer_direction"] = bool(
            np.allclose(theirs, -los, atol=1e-6))
        if "image_basis_u" in entry:
            u = np.asarray(entry["image_basis_u"], dtype=float)
            differ["contract_u_is_minus_pixel_x"] = bool(np.allclose(u, -ours[0], atol=1e-6))
            differ["contract_v_matches_pixel_y"] = bool(np.allclose(
                np.asarray(entry["image_basis_v"], dtype=float), ours[1], atol=1e-6))
        if "basis_matrix" in entry:
            differ["basis_matrix_matches"] = bool(np.allclose(
                np.asarray(entry["basis_matrix"], dtype=float), ours, atol=1e-6))
        differ["contract_image_plane_transform"] = entry.get("image_plane_transform")
        differ["contract_roll_deg"] = entry.get("roll_deg")
        out["views"][view] = differ
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Independent O1-O5 view geometry audit")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    provenance = {
        "schema": "galfold.view_domain_resolution.view_provenance/v1",
        "angles_deg": {k: list(v) for k, v in VIEW_ANGLES_DEG.items()},
        "equations": {
            "observer_direction": "d = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))",
            "camera_forward": "n = -d",
            "reference_axis": "ref = +z if |n_z| < 0.9 else +y",
            "pixel_x": "x = normalise(ref x n)",
            "pixel_y": "y = n x x",
            "camera_map": "X_cam = (X_sim - c) @ B.T with B rows (x, y, n)",
            "pixel_map": "col = x/pixel + npix/2 - 0.5 ; row = y/pixel + npix/2 - 0.5",
            "image_plane": "delivered FITS = documented projection composed with the effective operator",
        },
        "sources": SOURCES,
        "label_space": equivalence_counts(),
        "label_folds": label_folds(),
        "components": {
            "published": {
                "observer_polar_angles": "Baes et al. 2024 Table 1, reused by TSA DR2",
                "field_of_view_kpc": 80.0, "pixel_scale_kpc": 0.1, "n_pixels": 800,
            },
            "derived_here": {
                "camera_forward": "n = -d",
                "pixel_axes": "reference-axis rule, x = normalise(ref x n), y = n x x",
                "basis_matrix": "rows (pixel_x, pixel_y, camera_forward), det +1",
                "signed_los": "distance along +n grows away from the observer",
            },
            "empirical": {
                "effective_image_plane_operator": [[-1, 0], [0, 1]],
                "how": ("cross-pipeline re-acquisition, 12 galaxies x 5 views, "
                        "corr_xmirror >= 0.9999 and mass ratio 1.0000"),
            },
            "unresolved": {
                "absolute_handedness_vs_sky": "the delivered plane's parity relative to the "
                                              "physical sky is not determined by any evidence here",
                "depth_sign": "near/far order along the view axis is invisible in a scalar map",
                "roll_relative_to_north": "only the empirical operator is identified, not a "
                                          "camera roll angle",
                "wcs_axes": "the FITS headers carry no usable CTYPE/axis order",
            },
        },
        "phase1_labels": PHASE1_LABELS,
    }
    (args.out / "view_source_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    bases = audit_bases()
    bases["schema"] = "galfold.view_domain_resolution.camera_basis_audit/v1"
    bases["image_plane"] = audit_image_plane()
    bases["comparison_with_shipped_contract"] = compare_with_contract()
    (args.out / "camera_basis_audit.json").write_text(json.dumps(bases, indent=2) + "\n")
    print(json.dumps({"views": list(VIEWS),
                      "determinants": {v: bases["views"][v]["determinant"] for v in VIEWS},
                      "label_space": bases["label_non_identifiability"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
