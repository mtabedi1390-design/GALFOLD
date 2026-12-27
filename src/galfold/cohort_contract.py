"""Canonical Cohort-128 data contract: split, views, target domain, preprocessing.

This module is the single authority for what a Cohort-128 training sample *is*. It
exists because the forensic audit (``docs/evidence/cohort128_forensic/``) found the
previous loader violated four scientific contracts:

===================================  ===========================================
defect in the old loader              what this module enforces
===================================  ===========================================
re-split the cohort with seed 2026     :func:`load_canonical_split` reads the
                                       committed ``split.json`` and verifies its
                                       checksum; there is no regeneration path
mass target included wind particles    the target is built from ``SFT > 0`` only,
                                       by the builder that consumes this contract
views oriented by the galaxy's own     :data:`VIEW_CONTRACT` uses the published
angular momentum (oracle)              O1-O5 lines of sight; no particle-derived
                                       orientation is representable here
galaxy-adaptive target box             :data:`TARGET_CONTRACT` fixes one 80 kpc
                                       cube for every galaxy
===================================  ===========================================

The camera information is *deliberately incomplete* and says so. The published
angles fix five lines of sight; they do not fix the image plane. The in-plane roll
and parity come from the documented Phase-1 calibration (measured on the reserved
audit galaxies, with a 20-40 kpc held-out annulus), and the depth sign is a stated
convention. ``geometry_verified`` stays ``False``: nothing here licenses a claim
that the full 3D camera is known, and the x-mirror is an image-plane operation that
must never be used as a 3D basis.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------- versions
DATA_CONTRACT_VERSION = "cohort128-data/v2"
TENSOR_SCHEMA_VERSION = "cohort128-tensors/v1"
PREPROCESSING_VERSION = "cohort128-preproc/asinh-robust/v1"
VIEW_CONTRACT_VERSION = "cohort128-views/effective-operator-v2"

#: the image-plane operator between the documented projection and the delivered DR2 FITS
#: plane, established empirically (12 cohort galaxies x 5 views, r >= 0.9999, mass ratio
#: 1.0000) and re-verified held-out in the view/domain/resolution mission. It is the same
#: operation for every view and it is a reflection, not a 3D rotation.
EFFECTIVE_IMAGE_OPERATOR = ((-1.0, 0.0), (0.0, 1.0))

#: ``camera_forward = -v_obs``: the frame the stored tensors live in is built from the
#: forward axis, not from the observer position, because the effective operator is
#: absorbed at ingestion.
REFERENCE_AXIS_RULE = ("ref = +z unless |n_z| >= 0.9, then +y; pixel_x = normalise(ref x n); "
                       "pixel_y = n x pixel_x")
TARGET_CONTRACT_VERSION = "cohort128-target/fov80-n64/v2"

# ------------------------------------------------------------------- identities
SNAPSHOT = 99
RUN = "TNG50-1"
COHORT_SIZE = 128
SPLIT_SEED = 2027
SPLIT_SHA256 = "cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe"
EXPECTED_COUNTS = {"train": 89, "val": 21, "test": 18}

#: the ten camera-audit galaxies stay reserved and must never enter any partition
RESERVED_SUBHALO_IDS = (63871, 63891, 184935, 208816, 208818,
                        418335, 544697, 582137, 601997, 610988)

#: frozen operational image-plane transform (R2 camera contract v6)
FROZEN_IMAGE_MATRIX = ((-1, 0), (0, 1))

# ------------------------------------------------------------------- the inputs
BANDS: Tuple[str, ...] = ("u", "g", "r", "i", "z")
VIEWS: Tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5")
DUST_TREATMENT = "attenuated"
INTENSITY_UNIT = "MJy/sr"

#: the only archive members that may enter the model input
INPUT_ALLOWLIST: Tuple[str, ...] = tuple(
    f"{view}_SDSS_{band}" for view in VIEWS for band in BANDS)

#: instrument prefixes that identify a broadband intensity image in the archive
INSTRUMENT_PREFIXES: Tuple[str, ...] = (
    "SDSS_", "WISE_", "2MASS_", "VISTA_", "UKIDSS_", "PACS_", "SPIRE_",
    "GALEX_", "SCUBA2_",
)

#: views the archive also contains but the contract cannot use: FO/EO images are built
#: along the galaxy's own angular-momentum axis, i.e. an oracle orientation.
UNSUPPORTED_VIEWS: Tuple[str, ...] = ("FO", "EO")

#: members that are physical targets or diagnostics and must never be inputs
FORBIDDEN_INPUT_TOKENS: Tuple[str, ...] = (
    "stellarmass", "gasmass", "dustmass", "sfr", "stellarage",
    "gasmetallicity", "stellarmetallicity",
)

#: published observer angles, Baes et al. (2024) A&A 683 A181 section 2.4.3 / Table 1;
#: DR2 keeps the DR1 directions (Baes et al. 2026 section 2.2.3).
PUBLISHED_ANGLES = {
    "O1": (60.279459, 99.800435),
    "O2": (98.997076, -19.706009),
    "O3": (109.839470, -146.239796),
    "O4": (30.457794, -94.086488),
    "O5": (149.542206, 85.913512),
}

#: per-view in-plane calibration from docs/PHASE_1_LOS_REVISED_RESULT.md, measured on
#: the reserved audit galaxies on the inner 20 kpc with 20-40 kpc held out. These are
#: frozen conventions, not fitted here and not derived from any Cohort-128 target.
PHASE1_CALIBRATION = {
    "O1": {"roll_deg": 275.0, "parity_flip": True, "depth_sign": 1.0},
    "O2": {"roll_deg": 273.0, "parity_flip": True, "depth_sign": 1.0},
    "O3": {"roll_deg": 117.0, "parity_flip": True, "depth_sign": 1.0},
    "O4": {"roll_deg": 183.0, "parity_flip": False, "depth_sign": -1.0},
    "O5": {"roll_deg": 93.0, "parity_flip": True, "depth_sign": 1.0},
}


class ContractError(RuntimeError):
    """Raised when the data cannot satisfy the declared scientific contract."""


# -------------------------------------------------------------------- view math
def los_from_angles(theta_deg: float, phi_deg: float) -> np.ndarray:
    """Observer direction ``d`` in the simulation frame (polar from +z, azimuth +x->+y)."""
    theta, phi = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.array([np.sin(theta) * np.cos(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(theta)], dtype=float)


def image_basis(los: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic in-plane axes ``(u, v)`` from a line of sight.

    The construction is the documented operational one: pick a reference axis that is
    not parallel to the LOS, then ``u = ref x n``, ``v = n x u``. It fixes a
    right-handed (u, v, n) triad. It does *not* determine which in-plane rotation the
    observer used -- that is the calibrated ``roll`` nuisance, kept separate.
    """
    n = np.asarray(los, dtype=float)
    norm = np.linalg.norm(n)
    if not np.isfinite(norm) or norm == 0:
        raise ContractError(f"invalid line of sight {los!r}")
    n = n / norm
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


#: the decision file written by the view/domain/resolution audit. Until it exists the
#: contract reports both verification flags as false: a claim needs evidence on disk.
VIEW_DECISION_EVIDENCE = ("docs/evidence/view_domain_resolution/camera_contract_decision.json")


def _view_flags() -> Dict[str, bool]:
    """Read the two verification states from committed evidence, defaulting to false."""
    path = Path(__file__).resolve().parents[2] / VIEW_DECISION_EVIDENCE
    flags = {"simulation_view_contract_verified": False, "geometry_verified": False}
    if path.exists():
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return flags
        for key in flags:
            flags[key] = bool(payload.get(key, False))
    return flags


def camera_forward(view: str) -> np.ndarray:
    """``camera_forward = -v_obs`` for one view (documented convention)."""
    if view not in PUBLISHED_ANGLES:
        raise ContractError(f"unknown view {view!r}")
    return -los_from_angles(*PUBLISHED_ANGLES[view])


def camera_frame(view: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frame the stored tensors are in: ``(pixel_x, pixel_y, camera_forward)``.

    The reference-axis rule is the repository convention documented in
    :data:`REFERENCE_AXIS_RULE`. The triad is right-handed by construction, so the 3x3
    matrix with these rows has determinant +1; the delivered FITS plane differs from this
    frame by :data:`EFFECTIVE_IMAGE_OPERATOR`, which is absorbed once at ingestion.
    """
    n = camera_forward(view)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    return x, y, n


def view_contract() -> Dict[str, Dict[str, object]]:
    """Explicit, versioned view metadata. Unresolved fields stay unresolved.

    Version 2 records the frame the *tensors* are in (``camera_forward``), not the
    observer-frame basis that version 1 reported. That is a metadata correction, not a
    change of the applied transform: the tensors have always been the delivered FITS
    plane composed once with the effective operator, and a regression test asserts it.

    The legacy per-view ``roll_deg`` / ``parity_flip`` / ``depth_sign`` labels are kept for
    provenance but marked as a **superseded, non-identifiable label set**: the calibration
    label space (2 axis x 2 parity x 72 rolls) contains only 144 distinct image operators,
    and the values below were produced in a different image-frame convention. They must not
    be used as camera rolls.
    """
    out: Dict[str, Dict[str, object]] = {}
    for view in VIEWS:
        theta, phi = PUBLISHED_ANGLES[view]
        observer = los_from_angles(theta, phi)
        x, y, n = camera_frame(view)
        u, v = image_basis(observer)
        calib = PHASE1_CALIBRATION[view]
        out[view] = {
            "view_id": view,
            "published_theta_deg": theta,
            "published_phi_deg": phi,
            # observer frame (documented angles)
            "observer_direction": [round(float(c), 6) for c in observer],
            "camera_forward": [round(float(c), 6) for c in n],
            "los_unit": [round(float(c), 6) for c in observer],
            "los_unit_meaning": "observer direction d; camera_forward = -d",
            "observer_frame_u": [round(float(c), 6) for c in u],
            "observer_frame_v": [round(float(c), 6) for c in v],
            "image_basis_u": [round(float(c), 6) for c in u],
            "image_basis_v": [round(float(c), 6) for c in v],
            "image_basis_note": ("observer-frame basis, kept for continuity: it is -pixel_x "
                                 "and pixel_y of the stored tensor frame"),
            # tensor frame
            "tensor_pixel_x": [round(float(c), 6) for c in x],
            "tensor_pixel_y": [round(float(c), 6) for c in y],
            "basis_matrix": [[round(float(c), 6) for c in row] for row in (x, y, n)],
            "basis_convention": "rows (pixel_x, pixel_y, camera_forward); X_cam = X_rel @ B.T",
            "basis_determinant": round(float(np.linalg.det(np.vstack([x, y, n]))), 12),
            "reference_axis_rule": REFERENCE_AXIS_RULE,
            "image_plane_transform": [[int(c) for c in row] for row in EFFECTIVE_IMAGE_OPERATOR],
            "image_plane_transform_status": "empirically established, applied exactly once",
            "simulation_view_contract_verified": _view_flags()["simulation_view_contract_verified"],
            "simulation_view_contract_evidence": {
                "angles": ("Baes et al. (2024) A&A 683 A181 Table 1; DR2 keeps the DR1 "
                           "directions (Baes et al. 2026 section 2.2.3)"),
                "operator": ("docs/evidence/view_domain_resolution/view_validation.json: "
                             "held-out cohort projections, r >= 0.9999, mass ratio 1.0000, "
                             "and docs/evidence/cohort128_forensic/reacquisition (12 galaxies)"),
            },
            # legacy labels, recorded but not used as camera parameters
            "legacy_phase1_labels": {
                "status": "superseded_non_identifiable_label_set",
                "roll_deg": calib["roll_deg"],
                "parity_flip": calib["parity_flip"],
                "depth_sign": calib["depth_sign"],
                "why_not_used": ("the label space (2 axis x 2 parity x 72 rolls) realises only "
                                 "144 distinct image operators, so the labels are not "
                                 "individually identifiable; and these per-view values were "
                                 "produced by a fitting pipeline whose source is not in this "
                                 "repository, whereas the delivered data are reproduced by the "
                                 "single effective operator above"),
            },
            "roll_deg": calib["roll_deg"],
            "parity_flip": calib["parity_flip"],
            "depth_sign": calib["depth_sign"],
            "depth_sign_status": "convention, not measured (mass projection is symmetric "
                                 "under LOS reversal)",
            "los_provenance": "Baes et al. (2024) A&A 683 A181 Table 1; DR2 keeps the "
                              "DR1 directions (Baes et al. 2026 section 2.2.3)",
            "inplane_provenance": ("effective operator established empirically; the earlier "
                                   "per-view roll labels are superseded"),
            "geometry_verified": _view_flags()["geometry_verified"],
            "unresolved": [
                "absolute handedness of the delivered FITS plane relative to the physical sky "
                "(the array-index map is orientation reversing)",
                "near/far orientation is a convention, not an observable in a scalar map",
                "the renderer's absolute roll is identified only through the empirical "
                "operator, not documented",
                "WCS axis semantics (CTYPE/axis order) are not established in the DR2 headers",
                "the galaxy-centring convention is provisional",
            ],
        }
    return out


# ------------------------------------------------------------------- the split
@dataclass(frozen=True)
class Sample:
    """One view of one galaxy. A view is never an independent object."""

    galaxy_id: int
    snapshot: int
    partition: str
    view_id: str
    band_order: Tuple[str, ...] = BANDS
    data_contract_version: str = DATA_CONTRACT_VERSION

    def as_dict(self) -> Dict[str, object]:
        return {"galaxy_id": self.galaxy_id, "snapshot": self.snapshot,
                "partition": self.partition, "view_id": self.view_id,
                "band_order": list(self.band_order),
                "data_contract_version": self.data_contract_version}


@dataclass(frozen=True)
class CanonicalSplit:
    """The committed galaxy-level partition, verified and immutable."""

    partitions: Dict[str, Tuple[int, ...]]
    membership_sha256: str
    seed: int
    source_path: str
    reserved: Tuple[int, ...] = RESERVED_SUBHALO_IDS

    @property
    def all_ids(self) -> Tuple[int, ...]:
        return tuple(sorted(i for ids in self.partitions.values() for i in ids))

    def partition_of(self, galaxy_id: int) -> str:
        for name, ids in self.partitions.items():
            if galaxy_id in ids:
                return name
        raise ContractError(f"galaxy {galaxy_id} is not in the canonical split")

    def samples(self, partition: str, views: Sequence[str] = VIEWS) -> List[Sample]:
        if partition not in self.partitions:
            raise ContractError(f"unknown partition {partition!r}; "
                                f"expected one of {sorted(self.partitions)}")
        unknown = sorted(set(views) - set(VIEWS))
        if unknown:
            raise ContractError(f"views {unknown} are outside the contracted view set "
                                f"{VIEWS}; FO/EO need an angular-momentum axis")
        return [Sample(galaxy_id=gid, snapshot=SNAPSHOT, partition=partition, view_id=view)
                for gid in self.partitions[partition] for view in views]


def _membership_sha256(partitions: Dict[str, Sequence[int]]) -> str:
    payload = json.dumps({k: sorted(int(i) for i in v) for k, v in sorted(partitions.items())},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_canonical_split(path: str | Path,
                         expected_sha256: str = SPLIT_SHA256,
                         expected_counts: Optional[Dict[str, int]] = None) -> CanonicalSplit:
    """Load and *verify* the committed split. Fails closed; never regenerates.

    A caller that cannot provide this file gets an exception, not a fresh split. The
    The legacy seeded re-split helper lives in ``acquire_cohort`` for independent
    experiments; it is deliberately unreachable from this module.
    """
    path = Path(path)
    if not path.exists():
        raise ContractError(f"canonical split missing: {path} (no fallback split exists)")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ContractError(f"canonical split is not valid JSON: {exc}") from exc

    partitions_raw = payload.get("partitions")
    if not isinstance(partitions_raw, dict) or not partitions_raw:
        raise ContractError("canonical split has no partitions")

    partitions: Dict[str, Tuple[int, ...]] = {}
    for name, block in partitions_raw.items():
        ids = block.get("subhalo_ids") if isinstance(block, dict) else block
        if not isinstance(ids, list) or not ids:
            raise ContractError(f"partition {name!r} has no subhalo ids")
        partitions[str(name)] = tuple(int(i) for i in ids)

    counts = {k: len(v) for k, v in partitions.items()}
    if expected_counts is not None and counts != dict(expected_counts):
        raise ContractError(f"partition counts {counts} do not match the contract "
                            f"{dict(expected_counts)}")

    all_ids = [i for ids in partitions.values() for i in ids]
    if len(all_ids) != COHORT_SIZE:
        raise ContractError(f"split holds {len(all_ids)} galaxies, contract requires "
                            f"{COHORT_SIZE}")
    if len(set(all_ids)) != len(all_ids):
        dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
        raise ContractError(f"galaxies appear in more than one partition: {dupes}")
    overlap = sorted(set(all_ids) & set(RESERVED_SUBHALO_IDS))
    if overlap:
        raise ContractError(f"reserved camera-audit galaxies found in the split: {overlap}")

    declared = payload.get("membership_sha256")
    recomputed = _membership_sha256(partitions)
    if declared and declared != recomputed:
        raise ContractError("split membership does not match its own declared checksum")
    if expected_sha256 and recomputed != expected_sha256:
        raise ContractError(f"split membership checksum {recomputed} does not match the "
                            f"contract {expected_sha256}")

    seed = int(payload.get("seed", SPLIT_SEED))
    if seed != SPLIT_SEED:
        raise ContractError(f"split seed {seed} is not the contracted {SPLIT_SEED}")

    return CanonicalSplit(partitions=partitions, membership_sha256=recomputed, seed=seed,
                          source_path=str(path))


# ----------------------------------------------------------------- the target
@dataclass(frozen=True)
class TargetContract:
    """One fixed physical volume for every galaxy."""

    extent_kpc: float = 80.0
    n_vox: int = 64
    axis_order: Tuple[str, ...] = ("x", "y", "z")
    quantity: str = "stellar_mass_per_voxel"
    unit: str = "Msun"
    density_unit: str = "Msun/kpc^3"
    centering: str = "SubhaloPos"
    boundary: str = ("particles outside the cube are excluded and reported; CIC weights of "
                     "particles whose stencil crosses a face are renormalised over the in-grid "
                     "corners, so deposition is exactly conservative")
    version: str = TARGET_CONTRACT_VERSION

    @property
    def voxel_kpc(self) -> float:
        return self.extent_kpc / self.n_vox

    @property
    def voxel_volume_kpc3(self) -> float:
        return self.voxel_kpc ** 3

    def as_dict(self) -> Dict[str, object]:
        return {"version": self.version, "extent_kpc": self.extent_kpc,
                "n_vox": self.n_vox, "voxel_kpc": self.voxel_kpc,
                "voxel_volume_kpc3": self.voxel_volume_kpc3,
                "axis_order": list(self.axis_order), "quantity": self.quantity,
                "unit": self.unit, "density_unit": self.density_unit,
                "centering": self.centering, "boundary": self.boundary,
                "note": ("voxel values are masses in Msun; density is mass divided by "
                         f"{self.voxel_volume_kpc3} kpc^3 and is a derived view of the "
                         "same array, never an independent target")}


TARGET_CONTRACT = TargetContract()

#: The Full-DR2 128^3 target contract (Mission 7). Same 80 kpc domain, same quantity and the
#: same deposition rule as the 64^3 contract; only the grid changes (0.625 kpc voxels,
#: 0.244140625 kpc^3 per voxel). It is a *separate* contract so a 64^3 dataset can never be
#: mistaken for it, and so the 64^3 baseline stays immutable.
TARGET_128_VERSION = "full-dr2-target/fov80-n128/v1"
TARGET_128 = TargetContract(extent_kpc=80.0, n_vox=128, version=TARGET_128_VERSION)

SUPPORTED_TARGETS: Dict[str, TargetContract] = {
    TARGET_CONTRACT.version: TARGET_CONTRACT,
    TARGET_128_VERSION: TARGET_128,
}


def target_by_version(version: str) -> TargetContract:
    """Resolve an approved target contract by version; refuse anything else."""
    try:
        return SUPPORTED_TARGETS[str(version)]
    except KeyError:
        raise ContractError(
            f"target contract {version!r} is not approved; known versions are "
            f"{sorted(SUPPORTED_TARGETS)}") from None


def voxelise(rel_kpc: np.ndarray, mass: np.ndarray, contract: TargetContract = TARGET_CONTRACT):
    """Trilinear (CIC) deposition into the fixed cube. Returns ``(volume, diagnostics)``.

    Mass outside the cube is excluded and reported; it is never folded back in and the
    volume is never renormalised.
    """
    n, half = contract.n_vox, contract.extent_kpc / 2.0
    inside = (np.abs(rel_kpc) <= half).all(axis=1)
    pos = (rel_kpc[inside] + half) / contract.voxel_kpc - 0.5
    w = mass[inside]
    out_of_domain = float(mass[~inside].sum())

    grid = np.zeros((n, n, n), dtype=np.float64)
    idx0 = np.floor(pos).astype(int)
    frac = pos - idx0

    # CIC weights for the eight corners, then a boundary rule that keeps the deposition
    # exactly conservative: a particle inside the cube whose stencil pokes through a face
    # has the outside corners dropped and the surviving weights renormalised to one. No
    # mass is invented, none is lost, and the whole cube is never rescaled to hide a
    # deficit -- the aggregate residual is reported and is zero by construction.
    contributions = []
    total_weight = np.zeros(pos.shape[0], dtype=np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = (frac[:, 0] if dx else 1 - frac[:, 0]) * \
                         (frac[:, 1] if dy else 1 - frac[:, 1]) * \
                         (frac[:, 2] if dz else 1 - frac[:, 2])
                ix, iy, iz = idx0[:, 0] + dx, idx0[:, 1] + dy, idx0[:, 2] + dz
                ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (iz >= 0) & (iz < n)
                contributions.append((ix, iy, iz, ok, weight))
                total_weight += np.where(ok, weight, 0.0)
    if pos.shape[0] and np.any(total_weight <= 0):
        raise ContractError("a particle inside the cube has no in-grid CIC weight")
    for ix, iy, iz, ok, weight in contributions:
        keep = np.where(ok, weight / np.where(total_weight > 0, total_weight, 1.0), 0.0)
        np.add.at(grid, (ix[ok], iy[ok], iz[ok]), (w * keep)[ok])

    in_domain = float(mass[inside].sum())
    deposited = float(grid.sum())
    total = float(mass.sum())
    return grid, {
        "total_stellar_mass_msun": total,
        "in_domain_mass_msun": in_domain,
        "out_of_domain_mass_msun": out_of_domain,
        "out_of_domain_fraction": (out_of_domain / total) if total else None,
        "deposited_mass_msun": deposited,
        "deposition_residual_msun": deposited - in_domain,
        "relative_conservation_residual": ((deposited - in_domain) / in_domain) if in_domain else None,
        "boundary_rule": ("CIC weights of a particle whose stencil crosses a face are "
                          "renormalised over the in-grid corners; deposition is exactly "
                          "conservative and the cube is never rescaled"),
        "n_particles_in_domain": int(inside.sum()),
        "n_particles_out_of_domain": int((~inside).sum()),
        "voxel_kpc": contract.voxel_kpc,
        "voxel_volume_kpc3": contract.voxel_volume_kpc3,
        "axis_order": list(contract.axis_order),
        "renormalised": False,
    }


# ---------------------------------------------------------------- preprocessing
@dataclass(frozen=True)
class Normalization:
    """Train-fitted, per-band asinh + robust centring. Never fitted per image."""

    bands: Tuple[str, ...]
    scale_mjy_sr: Dict[str, float]
    centre: Dict[str, float]
    spread: Dict[str, float]
    transform: str = "asinh(x/scale); then (f - centre)/spread"
    source_split_sha256: str = SPLIT_SHA256
    fit_partitions: Tuple[str, ...] = ("train",)
    version: str = PREPROCESSING_VERSION
    unit_in: str = INTENSITY_UNIT
    unit_out: str = "dimensionless"
    n_images: int = 0
    nan_policy: str = "non-finite values are replaced by 0 MJy/sr before the transform"
    clip_policy: str = "no clipping; the transform is monotonic and unbounded negative values stay finite"

    def as_dict(self) -> Dict[str, object]:
        return {"version": self.version, "transform": self.transform,
                "bands": list(self.bands),
                "scale_mjy_sr": self.scale_mjy_sr, "centre": self.centre,
                "spread": self.spread,
                "source_split_sha256": self.source_split_sha256,
                "fit_partitions": list(self.fit_partitions),
                "unit_in": self.unit_in, "unit_out": self.unit_out,
                "n_images_fitted": self.n_images,
                "nan_policy": self.nan_policy, "clip_policy": self.clip_policy,
                "note": ("statistics come from training galaxies only; validation and test "
                         "input is transformed with these exact numbers")}

    def apply(self, images: np.ndarray) -> np.ndarray:
        """Apply to ``(C, H, W)`` intensity in MJy/sr, band axis first."""
        images = np.asarray(images, dtype=np.float64)
        if images.ndim != 3 or images.shape[0] != len(self.bands):
            raise ContractError(f"expected (C={len(self.bands)}, H, W), got {images.shape}")
        out = np.empty_like(images, dtype=np.float64)
        for index, band in enumerate(self.bands):
            plane = images[index]
            plane = np.where(np.isfinite(plane), plane, 0.0)
            transformed = np.arcsinh(plane / self.scale_mjy_sr[band])
            out[index] = (transformed - self.centre[band]) / self.spread[band]
        return out.astype(np.float32)

    def invert(self, normalized: np.ndarray) -> np.ndarray:
        """Recover the physical intensity in MJy/sr from the stored transform.

        The transform is invertible for every finite input: no clipping was applied and
        asinh is monotonic. Non-finite stored values may have been replaced by 0 MJy/sr
        at apply time, which is recorded as the NaN policy.
        """
        values = np.asarray(normalized, dtype=np.float64)
        if values.ndim != 3 or values.shape[0] != len(self.bands):
            raise ContractError(f"expected (C={len(self.bands)}, H, W), got {values.shape}")
        out = np.empty_like(values)
        for index, band in enumerate(self.bands):
            transformed = values[index] * self.spread[band] + self.centre[band]
            out[index] = self.scale_mjy_sr[band] * np.sinh(transformed)
        return out


def fit_normalization(images_by_band: Dict[str, List[np.ndarray]],
                      source_split_sha256: str = SPLIT_SHA256,
                      fit_partitions: tuple = ("train",)) -> Normalization:
    """Fit the documented transform from a set of *training* images only.

    ``scale`` is a robust intensity scale (the 90th percentile of positive values), so
    the asinh is near-linear at faint pixels and logarithmic in the bright core. The
    centre and spread are the median and the 1-99 percentile width of the transformed
    values, which keeps the output roughly in [-1, 1] without clipping anything.
    """
    scale, centre, spread = {}, {}, {}
    n_images = 0
    for band in BANDS:
        stack = images_by_band.get(band)
        if not stack:
            raise ContractError(f"no training images for band {band}; refusing to fit")
        values = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in stack])
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ContractError(f"band {band} has no finite training pixels")
        positive = values[values > 0]
        # a scale of zero would make asinh undefined; fall back to the pixel spread
        scale[band] = float(np.percentile(positive, 90)) if positive.size else float(np.ptp(values))
        if scale[band] <= 0:
            scale[band] = float(np.std(values)) or 1.0
        transformed = np.arcsinh(values / scale[band])
        centre[band] = float(np.median(transformed))
        lo, hi = np.percentile(transformed, [1, 99])
        spread[band] = float(hi - lo) or 1.0
        n_images += len(stack)
    return Normalization(bands=BANDS, scale_mjy_sr=scale, centre=centre, spread=spread,
                         n_images=n_images, source_split_sha256=source_split_sha256,
                         fit_partitions=fit_partitions)


def load_normalization(path: str | Path,
                       expected_split_sha256: str = SPLIT_SHA256) -> Normalization:
    """Load preprocessing parameters, failing closed if they do not belong to this split."""
    path = Path(path)
    if not path.exists():
        raise ContractError(f"normalization artifact missing: {path} (no implicit fit)")
    payload = json.loads(path.read_text())
    if payload.get("source_split_sha256") != expected_split_sha256:
        raise ContractError("normalization was fitted for a different split checksum")
    if set(payload.get("fit_partitions", [])) != {"train"}:
        raise ContractError(f"normalization was not fitted on training data alone: "
                            f"{payload.get('fit_partitions')}")
    bands = tuple(payload.get("bands") or ())
    if bands != BANDS:
        raise ContractError(f"normalization bands {bands} do not match the contract {BANDS}")
    return Normalization(bands=bands, scale_mjy_sr=payload["scale_mjy_sr"],
                         centre=payload["centre"], spread=payload["spread"],
                         transform=payload.get("transform", Normalization.transform),
                         source_split_sha256=payload["source_split_sha256"],
                         fit_partitions=tuple(payload["fit_partitions"]),
                         version=payload.get("version", PREPROCESSING_VERSION),
                         unit_in=payload.get("unit_in", INTENSITY_UNIT),
                         unit_out=payload.get("unit_out", "dimensionless"),
                         n_images=int(payload.get("n_images_fitted", 0)))


# ----------------------------------------------------------------- member rules
def classify_member(name: str) -> Dict[str, str]:
    """Exhaustive classification of one archive member.

    Every member receives a category *and* a reason; there is no silent fall-through
    from a permissive prefix match to "input". The categories are:

    ``canonical_input``
        attenuated ``SDSS u,g,r,i,z`` image in one of the five published views.
    ``diagnostic_dustfree``
        the dust-free counterpart; kept for controlled comparison, never an input.
    ``diagnostic_reference``
        published ``stellarmass`` surface density; the forbidden target shortcut.
    ``optical_unsupported_view``
        a broadband image in ``FO``/``EO``, which need an angular-momentum axis.
    ``auxiliary_filter_unsupported``
        a broadband image in another instrument (GALEX, PACS, SPIRE, WISE, ...).
    ``physical_map_unsupported``
        a physical-property layer (gas mass, SFR, metallicity, age, ...).
    ``auxiliary_metadata``
        a non-FITS member.
    """
    base = Path(name).name
    lower = base.lower()
    if not lower.endswith((".fits", ".fit", ".fits.gz")):
        return {"category": "auxiliary_metadata", "reason": "not a FITS product"}
    galaxy = next((part for part in base.split("_") if part.lower().startswith("tng")), None)

    stem = lower.rsplit(".", 1)[0]
    nodust = stem.endswith("_nodust")
    if nodust:
        stem = stem[: -len("_nodust")]
    if stem.endswith(".fits"):
        stem = stem[: -len(".fits")]
    parts = stem.split("_")
    dust = "nodust" if nodust else "attenuated"

    if "stellarmass" in stem:
        return {"category": "diagnostic_reference", "dust_treatment": dust,
                "reason": "published stellar-mass surface density; the forbidden target "
                          "shortcut, never a model input"}

    view = next((v for v in VIEWS + UNSUPPORTED_VIEWS if v.lower() in parts), None)
    instrument = next((p[:-1].lower() for p in INSTRUMENT_PREFIXES
                       if p[:-1].lower() in parts), None)
    band = None
    if instrument is not None:
        index = parts.index(instrument)
        band = "_".join(parts[index + 1:]) or None

    if view is not None and instrument == "sdss" and band is not None:
        if view in UNSUPPORTED_VIEWS:
            return {"category": "optical_unsupported_view", "view": view,
                    "band": band, "dust_treatment": dust,
                    "reason": "SDSS broadband image in FO/EO; those views are built along "
                              "the galaxy's angular-momentum axis, an oracle orientation "
                              "the contract does not permit"}
        if band not in BANDS:
            return {"category": "auxiliary_filter_unsupported", "view": view,
                    "band": band, "dust_treatment": dust,
                    "reason": f"SDSS filter {band!r} is outside the contracted u,g,r,i,z set"}
        if nodust:
            return {"category": "diagnostic_dustfree", "view": view, "band": band,
                    "dust_treatment": dust,
                    "reason": "dust-free image kept as a controlled-comparison diagnostic; "
                              "the model input is the attenuated product"}
        return {"category": "canonical_input", "view": view, "band": band,
                "galaxy": galaxy, "dust_treatment": dust,
                "reason": f"attenuated SDSS {band}-band intensity in view {view}"}

    if view is not None and instrument is not None:
        return {"category": "optical_unsupported_view" if view in UNSUPPORTED_VIEWS
                          else "auxiliary_filter_unsupported",
                "view": view, "band": band, "dust_treatment": dust,
                "reason": ("broadband image in FO/EO, which need an angular-momentum axis "
                           "and are excluded by the contract" if view in UNSUPPORTED_VIEWS
                           else f"broadband image from instrument {instrument!r}, outside "
                                f"the contracted SDSS five-band set")}

    if instrument is not None:
        return {"category": "auxiliary_filter_unsupported", "band": band,
                "dust_treatment": dust,
                "reason": "broadband image with no recognisable view token"}

    for token in FORBIDDEN_INPUT_TOKENS:
        if token in stem:
            return {"category": "physical_map_unsupported", "dust_treatment": dust,
                    "reason": f"physical-property map ({token}); diagnostic only, never a "
                              f"canonical input"}

    return {"category": "unrecognised", "dust_treatment": dust,
            "reason": "no contract rule matched this member"}


def audit_member_inventory(names: Sequence[str]) -> Dict[str, object]:
    """Classify a whole archive; the builder refuses to proceed on anything unrecognised."""
    per_member = [{"member": Path(n).name, **classify_member(n)} for n in names]
    counts: Dict[str, int] = {}
    by_category: Dict[str, List[str]] = {}
    for entry in per_member:
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
        by_category.setdefault(entry["category"], []).append(entry["member"])
    inputs = [e for e in per_member if e["category"] == "canonical_input"]
    expected = {f"{v}_SDSS_{b}" for v in VIEWS for b in BANDS}
    seen = {f"{e['view']}_SDSS_{e['band']}" for e in inputs}
    return {"counts_by_category": counts,
            "members": per_member,
            "members_by_category": {k: sorted(v) for k, v in by_category.items()},
            "n_members": len(per_member),
            "canonical_input_members": len(inputs),
            "missing_input_cells": sorted(expected - seen),
            "duplicate_input_cells": sorted(
                {cell for cell in seen
                 if sum(1 for e in inputs if f"{e['view']}_SDSS_{e['band']}" == cell) > 1}),
            "unrecognised": [e["member"] for e in per_member
                             if e["category"] == "unrecognised"],
            "clean": not [e for e in per_member if e["category"] == "unrecognised"],
            "complete": len(seen) == len(expected) and not (expected - seen)}


# ------------------------------------------------------------------- the dataset
@dataclass
class TensorSample:
    """One galaxy's materialised tensors and metadata, as stored by the builder."""

    galaxy_id: int
    snapshot: int
    partition: str
    input_images: Dict[str, np.ndarray]      # view -> (C, H, W) float32, MJy/sr
    target_mass: np.ndarray                  # (N, N, N) float32, Msun per voxel
    metadata: Dict[str, object] = field(default_factory=dict)

    def views(self) -> List[Sample]:
        return [Sample(galaxy_id=self.galaxy_id, snapshot=self.snapshot,
                       partition=self.partition, view_id=view)
                for view in sorted(self.input_images)]


@dataclass(frozen=True)
class DatasetContract:
    """Everything that differs between two datasets built on the same physical target.

    Cohort-128 and Full-DR2 share the target contract, the view contract and the
    preprocessing *method*; they differ in membership, split hash, counts and dataset
    schema version. Naming those differences here is what lets one reader serve both
    without either one inheriting the other's assumptions.
    """

    name: str
    split_sha256: str
    expected_counts: Dict[str, int]
    data_contract_version: str
    split_schema: str
    target: TargetContract = TARGET_CONTRACT
    reserved: Tuple[int, ...] = RESERVED_SUBHALO_IDS

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "split_sha256": self.split_sha256,
                "expected_counts": dict(self.expected_counts),
                "data_contract_version": self.data_contract_version,
                "split_schema": self.split_schema,
                "target": self.target.version,
                "reserved": list(self.reserved)}


COHORT128_CONTRACT = DatasetContract(
    name="cohort128",
    split_sha256=SPLIT_SHA256,
    expected_counts=dict(EXPECTED_COUNTS),
    data_contract_version=DATA_CONTRACT_VERSION,
    split_schema="galfold.cohort128.split/v1",
)


def load_contract_split(contract: DatasetContract, path: str | Path,
                        split_cls: type = CanonicalSplit) -> "CanonicalSplit":
    """Load a split file and check it against ``contract`` (fail closed)."""
    path = Path(path)
    if not path.exists():
        raise ContractError(f"{contract.name} split missing: {path}")
    payload = json.loads(path.read_text())
    if payload.get("schema") != contract.split_schema:
        raise ContractError(f"{contract.name} split schema {payload.get('schema')!r} "
                            f"is not {contract.split_schema!r}")
    declared = payload.get("membership_sha256")
    if declared != contract.split_sha256:
        raise ContractError(f"{contract.name} split checksum {declared!r} is not the "
                            f"contracted {contract.split_sha256!r}")
    partitions: Dict[str, Tuple[int, ...]] = {}
    for name, value in (payload.get("partitions") or {}).items():
        # two accepted shapes: a flat id list (Full-DR2) and the Cohort-128 record
        # shape {"n": ..., "subhalo_ids": [...], "tercile_composition": {...}}
        ids = value.get("subhalo_ids", value.get("ids")) if isinstance(value, dict) else value
        if ids is None:
            raise ContractError(f"{contract.name} partition {name!r} has no id list")
        partitions[name] = tuple(int(i) for i in ids)
    counts = {k: len(v) for k, v in partitions.items()}
    if counts != dict(contract.expected_counts):
        raise ContractError(f"{contract.name} partition counts {counts} do not match "
                            f"{dict(contract.expected_counts)}")
    ids = [i for part in partitions.values() for i in part]
    if len(ids) != len(set(ids)):
        raise ContractError(f"{contract.name} split contains duplicate galaxies")
    overlap = sorted(set(ids) & set(contract.reserved))
    if overlap:
        raise ContractError(f"reserved galaxies appear in the {contract.name} split: {overlap}")
    return split_cls(partitions=partitions, membership_sha256=declared,
                     seed=int(payload.get("seed", 0)), source_path=str(path),
                     reserved=tuple(contract.reserved))


class CanonicalDataset:
    """Read the canonical tensor dataset and expose it through the contract.

    Layout (one ``.npz`` per galaxy plus one manifest)::

        <root>/galaxies/<galaxy_id>.npz   images_<view> (C,H,W) float32 [MJy/sr],
                                          target (N,N,N) float32 [Msun/voxel], meta
        <root>/manifest.jsonl             one line per galaxy
        <root>/normalization.json         train-only preprocessing parameters
        <root>/dataset_manifest.json      schema versions, checksums, split checksum

    The reader refuses a dataset whose split checksum, schema version or target domain
    disagree with this contract.
    """

    def __init__(self, root: str | Path, split: Optional[CanonicalSplit] = None,
                 require_normalization: bool = True,
                 contract: DatasetContract = COHORT128_CONTRACT):
        self.root = Path(root)
        self.contract = contract
        manifest_path = self.root / "dataset_manifest.json"
        if not manifest_path.exists():
            raise ContractError(f"dataset manifest missing: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("data_contract_version") != contract.data_contract_version:
            raise ContractError("dataset was built under a different data contract version")
        self.split_sha = self.manifest.get("split_membership_sha256")
        if self.split_sha != contract.split_sha256:
            raise ContractError("dataset split checksum is not the contracted one")
        target = self.manifest.get("target_contract") or {}
        if (target.get("extent_kpc") != contract.target.extent_kpc
                or target.get("n_vox") != contract.target.n_vox):
            raise ContractError("dataset target domain does not match the contract")
        self.split = split or load_contract_split(
            contract, self.manifest.get("split_source") or "docs/evidence/cohort128/split.json")
        self.normalization: Optional[Normalization] = None
        if require_normalization:
            self.normalization = load_normalization(
                self.root / "normalization.json",
                expected_split_sha256=contract.split_sha256)

    def _galaxy_path(self, galaxy_id: int) -> Path:
        return self.root / "galaxies" / f"{galaxy_id}.npz"

    def samples(self, partition: str) -> List[Sample]:
        return self.split.samples(partition)

    def load(self, galaxy_id: int, partition: Optional[str] = None) -> TensorSample:
        path = self._galaxy_path(galaxy_id)
        if not path.exists():
            raise ContractError(f"galaxy {galaxy_id} is in the split but has no tensors")
        with np.load(path, allow_pickle=False) as blob:
            meta = json.loads(str(blob["meta"]))
            images = {view: blob[f"images_{view}"].astype(np.float32) for view in VIEWS
                      if f"images_{view}" in blob}
            target = blob["target"].astype(np.float32)
        if set(images) != set(VIEWS):
            raise ContractError(f"galaxy {galaxy_id} is missing views: "
                                f"{sorted(set(VIEWS) - set(images))}")
        for view, arr in images.items():
            if arr.shape != (len(BANDS), 100, 100):
                raise ContractError(f"galaxy {galaxy_id} view {view} has shape {arr.shape}")
            if not np.isfinite(arr).all():
                raise ContractError(f"galaxy {galaxy_id} view {view} has non-finite pixels")
        if target.shape != (self.contract.target.n_vox,) * 3:
            raise ContractError(f"galaxy {galaxy_id} target has shape {target.shape}")
        true_partition = self.split.partition_of(galaxy_id)
        if partition is not None and partition != true_partition:
            raise ContractError(f"galaxy {galaxy_id} belongs to {true_partition}, "
                                f"not {partition}")
        if meta.get("partition") != true_partition:
            raise ContractError(f"galaxy {galaxy_id} tensor metadata declares partition "
                                f"{meta.get('partition')} but the split says {true_partition}")
        return TensorSample(galaxy_id=galaxy_id, snapshot=int(meta.get("snapshot", SNAPSHOT)),
                            partition=true_partition, input_images=images,
                            target_mass=target, metadata=meta)

    def iter_partition(self, partition: str) -> Iterator[TensorSample]:
        for galaxy_id in self.split.partitions[partition]:
            yield self.load(galaxy_id, partition=partition)

    def model_input(self, sample: TensorSample, view: str) -> np.ndarray:
        """Normalised float32 ``(C, H, W)`` model input for one view."""
        if self.normalization is None:
            raise ContractError("normalization is required but was not loaded")
        return self.normalization.apply(sample.input_images[view])
