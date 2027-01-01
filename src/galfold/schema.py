"""Versioned, unit-explicit canonical particle catalog contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np


SCHEMA_NAME = "galfold.canonical_particle_catalog"
SCHEMA_VERSION = "1.1.0"
SUPPORTED_SCHEMA_VERSIONS = ("1.0.0", "1.1.0")
GENUINE_STAR_FILTER = "GFM_StellarFormationTime>0"


@dataclass(frozen=True)
class CosmologyMetadata:
    """Cosmological context for a simulation snapshot."""

    scale_factor: float
    redshift: float
    hubble_parameter: float

    def validate(self) -> None:
        values = (self.scale_factor, self.redshift, self.hubble_parameter)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Cosmological metadata must be finite.")
        if self.scale_factor <= 0 or self.hubble_parameter <= 0 or self.redshift < 0:
            raise ValueError("Scale factor and h must be positive; redshift must be non-negative.")
        if not np.isclose(self.scale_factor * (1.0 + self.redshift), 1.0, rtol=1e-6):
            raise ValueError("Scale factor and redshift are inconsistent.")


@dataclass(frozen=True)
class Provenance:
    """Identity of source data and the transformations that produced this catalog."""

    simulation: str
    run: str
    snapshot: int
    subhalo_id: int
    source_uri: str
    source_sha256: str
    source_coordinate_units: str
    source_mass_units: str
    coordinate_origin: str
    centering_method: str
    transformations: tuple[str, ...] = ()
    cosmology: Optional[CosmologyMetadata] = None

    def validate(self) -> None:
        for name in ("simulation", "run", "source_uri", "coordinate_origin", "centering_method"):
            if not getattr(self, name).strip():
                raise ValueError(f"Provenance field {name} must be non-empty.")
        if self.snapshot < 0 or self.subhalo_id < 0:
            raise ValueError("Snapshot and subhalo_id must be non-negative.")
        digest = self.source_sha256.lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256.")
        if self.source_coordinate_units not in {"ckpc/h", "physical_kpc"}:
            raise ValueError("source_coordinate_units must be 'ckpc/h' or 'physical_kpc'.")
        if self.source_mass_units not in {"Msun/h", "Msun"}:
            raise ValueError("source_mass_units must be 'Msun/h' or 'Msun'.")
        if self.cosmology is not None:
            self.cosmology.validate()


@dataclass(frozen=True)
class CanonicalParticleCatalog:
    """Simulation-independent stellar-particle data in physical units.

    Coordinates are physical kpc relative to an explicitly documented origin;
    particle masses are solar masses. This schema represents intrinsic stellar
    mass, not luminosity or an instrument-space observation.
    """

    coordinates_physical_kpc: np.ndarray
    masses_msun: np.ndarray
    particle_type: str
    provenance: Provenance
    particle_ids: Optional[np.ndarray] = None
    metadata: Mapping[str, Any] | None = None
    schema_name: str = SCHEMA_NAME
    schema_version: str = SCHEMA_VERSION
    # v1.1.0: genuine-star guarantee. ``stellar_formation_time`` (TNG
    # GFM_StellarFormationTime, in scale factor) must be > 0 for every
    # particle; ``genuine_star_filter`` names the applied filter. A catalog
    # without both cannot prove wind-phase particles were excluded.
    stellar_formation_time: Optional[np.ndarray] = None
    genuine_star_filter: Optional[str] = None

    def validate(self, require_genuine_stars: bool = False) -> None:
        if self.schema_name != SCHEMA_NAME or self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported catalog schema {self.schema_name}@{self.schema_version}.")
        if self.particle_type != "PartType4":
            raise ValueError("This catalog contract currently accepts stellar PartType4 only.")
        xyz = np.asarray(self.coordinates_physical_kpc)
        mass = np.asarray(self.masses_msun)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("coordinates_physical_kpc must have shape (N, 3).")
        if mass.ndim != 1 or mass.shape[0] != xyz.shape[0]:
            raise ValueError("masses_msun must have shape (N,) aligned with coordinates.")
        if xyz.shape[0] == 0:
            raise ValueError("A particle catalog cannot be empty.")
        if not np.issubdtype(xyz.dtype, np.number) or not np.issubdtype(mass.dtype, np.number):
            raise ValueError("Coordinates and masses must be numeric arrays.")
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(mass)):
            raise ValueError("Coordinates and masses must contain only finite values.")
        if np.any(mass <= 0):
            raise ValueError("All stellar particle masses must be strictly positive.")
        if self.particle_ids is not None:
            ids = np.asarray(self.particle_ids)
            if ids.ndim != 1 or ids.shape[0] != xyz.shape[0]:
                raise ValueError("particle_ids must have shape (N,) aligned with coordinates.")
            if len(np.unique(ids)) != len(ids):
                raise ValueError("particle_ids must be unique within the catalog.")
        self._validate_genuine_stars(require_genuine_stars)
        self.provenance.validate()

    def _validate_genuine_stars(self, require: bool) -> None:
        sft = None if self.stellar_formation_time is None else np.asarray(self.stellar_formation_time)
        if sft is not None:
            if sft.ndim != 1 or sft.shape[0] != np.asarray(self.coordinates_physical_kpc).shape[0]:
                raise ValueError("stellar_formation_time must be an (N,) array aligned with coordinates.")
            if not np.isfinite(sft).all() or not (sft > 0).all():
                raise ValueError(
                    "stellar_formation_time must be finite and > 0 for every particle: "
                    "wind-phase particles (GFM_StellarFormationTime == 0) must be excluded.")
            if self.genuine_star_filter != GENUINE_STAR_FILTER:
                raise ValueError(f"genuine_star_filter must be {GENUINE_STAR_FILTER!r} when SFT is present.")
        elif require:
            raise ValueError(
                "Genuine-star filter cannot be established: the catalog carries no "
                "stellar_formation_time field (Coordinates+Masses-only acquisition does not "
                "prove wind-phase exclusion). Re-acquire with GFM_StellarFormationTime.")

    @property
    def genuine_stars_proven(self) -> bool:
        """True only when every particle is proven to be a genuine star (SFT > 0)."""
        try:
            self._validate_genuine_stars(require=True)
            return True
        except ValueError:
            return False

    @property
    def particle_count(self) -> int:
        return int(np.asarray(self.masses_msun).shape[0])

    @property
    def total_mass_msun(self) -> float:
        return float(np.sum(self.masses_msun, dtype=np.float64))
