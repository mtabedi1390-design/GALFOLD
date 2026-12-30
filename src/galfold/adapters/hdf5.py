"""Strict read-only HDF5 adapter for canonical stellar-particle catalogs.

The adapter intentionally accepts only the canonical physical-unit schema.
It will not infer units from dataset names or convert source coordinates.
Required root attributes are: ``schema_name``, ``schema_version``,
``simulation``, ``run``, ``snapshot``, ``subhalo_id``, ``particle_type``,
``source_coordinate_units``, ``source_mass_units``, ``coordinate_origin``,
``centering_method``, ``transformations``, ``scale_factor``, ``redshift``,
``hubble_parameter``. Required datasets are ``Coordinates_physical_kpc``
with dataset attr ``units=physical_kpc`` and ``Masses_Msun`` with attr
``units=Msun``. Particle IDs are optional.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np

from ..schema import (
    GENUINE_STAR_FILTER,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    CanonicalParticleCatalog,
    CosmologyMetadata,
    Provenance,
)


COORDINATE_DATASET = "Coordinates_physical_kpc"
MASS_DATASET = "Masses_Msun"
PARTICLE_ID_DATASET = "ParticleIDs"

_REQUIRED_ATTRS = (
    "schema_name", "schema_version", "simulation", "run", "snapshot",
    "subhalo_id", "particle_type", "source_coordinate_units",
    "source_mass_units", "coordinate_origin", "centering_method",
    "transformations", "scale_factor", "redshift", "hubble_parameter",
)


def _text(value: object, key: str) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"HDF5 metadata attribute {key!r} must be a non-empty string.")
    return value


def _sha256(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


class CanonicalHDF5Adapter:
    """Read a validated canonical particle catalog without opening for writes."""

    def __init__(self, path: str | Path, *, chunk_rows: int = 65536) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if not isinstance(chunk_rows, int) or chunk_rows < 1:
            raise ValueError("chunk_rows must be a positive integer.")
        self.chunk_rows = chunk_rows

    def _metadata(self, handle: h5py.File) -> tuple[Provenance, tuple[str, ...]]:
        missing = [name for name in _REQUIRED_ATTRS if name not in handle.attrs]
        if missing:
            raise ValueError(f"Missing required HDF5 root attributes: {', '.join(missing)}")
        attrs = handle.attrs
        if _text(attrs["schema_name"], "schema_name") != SCHEMA_NAME:
            raise ValueError("Unsupported HDF5 schema_name.")
        if _text(attrs["schema_version"], "schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError("Unsupported HDF5 schema_version.")
        transformations_raw = attrs["transformations"]
        if isinstance(transformations_raw, bytes):
            transformations_raw = transformations_raw.decode("utf-8")
        if isinstance(transformations_raw, str):
            try:
                parsed_transformations = json.loads(transformations_raw)
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError("transformations must be a JSON array of non-empty strings.") from exc
            if not isinstance(parsed_transformations, list) or any(
                not isinstance(item, str) or not item.strip()
                for item in parsed_transformations
            ):
                raise ValueError("transformations must be a JSON array of non-empty strings.")
            transformations = tuple(parsed_transformations)
        elif isinstance(transformations_raw, (tuple, list, np.ndarray)):
            raw_items = list(transformations_raw)
            if any(not isinstance(item, (str, bytes, np.bytes_)) for item in raw_items):
                raise ValueError("transformations must contain only non-empty strings.")
            transformations = tuple(_text(item, "transformations") for item in raw_items)
        else:
            raise ValueError("transformations must be a JSON array of non-empty strings.")
        if not transformations:
            raise ValueError("transformations must document at least one applied transformation.")

        cosmology = CosmologyMetadata(
            scale_factor=float(attrs["scale_factor"]),
            redshift=float(attrs["redshift"]),
            hubble_parameter=float(attrs["hubble_parameter"]),
        )
        provenance = Provenance(
            simulation=_text(attrs["simulation"], "simulation"),
            run=_text(attrs["run"], "run"),
            snapshot=int(attrs["snapshot"]),
            subhalo_id=int(attrs["subhalo_id"]),
            source_uri=str(self.path.resolve()),
            source_sha256=_sha256(self.path),
            source_coordinate_units=_text(attrs["source_coordinate_units"], "source_coordinate_units"),
            source_mass_units=_text(attrs["source_mass_units"], "source_mass_units"),
            coordinate_origin=_text(attrs["coordinate_origin"], "coordinate_origin"),
            centering_method=_text(attrs["centering_method"], "centering_method"),
            transformations=transformations,
            cosmology=cosmology,
        )
        provenance.validate()
        return provenance, transformations

    @staticmethod
    def _validate_datasets(handle: h5py.File) -> tuple[h5py.Dataset, h5py.Dataset, h5py.Dataset | None]:
        if COORDINATE_DATASET not in handle or MASS_DATASET not in handle:
            raise ValueError(f"HDF5 must contain {COORDINATE_DATASET!r} and {MASS_DATASET!r}.")
        xyz, mass = handle[COORDINATE_DATASET], handle[MASS_DATASET]
        if not isinstance(xyz, h5py.Dataset) or not isinstance(mass, h5py.Dataset):
            raise ValueError("Coordinate and mass entries must be HDF5 datasets.")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"{COORDINATE_DATASET} must have shape (N,3).")
        if mass.ndim != 1 or mass.shape[0] != xyz.shape[0] or xyz.shape[0] == 0:
            raise ValueError(f"{MASS_DATASET} must be a non-empty (N,) array aligned with coordinates.")
        for dataset, expected in ((xyz, "physical_kpc"), (mass, "Msun")):
            if "units" not in dataset.attrs or _text(dataset.attrs["units"], "units") != expected:
                raise ValueError(f"Dataset {dataset.name} must declare units={expected!r}.")
        ids = handle.get(PARTICLE_ID_DATASET)
        if ids is not None and (not isinstance(ids, h5py.Dataset) or ids.ndim != 1 or ids.shape[0] != xyz.shape[0]):
            raise ValueError(f"{PARTICLE_ID_DATASET} must be an optional aligned (N,) dataset.")
        return xyz, mass, ids

    def iter_chunks(self) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
        """Yield aligned coordinate, mass, and optional ID chunks read-only."""
        with h5py.File(self.path, "r") as handle:
            self._metadata(handle)
            xyz, mass, ids = self._validate_datasets(handle)
            for start in range(0, xyz.shape[0], self.chunk_rows):
                stop = min(start + self.chunk_rows, xyz.shape[0])
                chunk_xyz = np.asarray(xyz[start:stop], dtype=np.float64)
                chunk_mass = np.asarray(mass[start:stop], dtype=np.float64)
                chunk_ids = np.asarray(ids[start:stop]) if ids is not None else None
                if not np.isfinite(chunk_xyz).all() or not np.isfinite(chunk_mass).all():
                    raise ValueError(f"Non-finite coordinates or masses in rows {start}:{stop}.")
                if np.any(chunk_mass <= 0):
                    raise ValueError(f"Non-positive particle mass in rows {start}:{stop}.")
                yield chunk_xyz, chunk_mass, chunk_ids

    def load_catalog(self, require_genuine_stars: bool = False) -> CanonicalParticleCatalog:
        """Materialize the selected particle fields into canonical arrays.

        ``require_genuine_stars=True`` (the scientific default for stellar-mass
        targets) fails closed unless the file carries ``stellar_formation_time``
        with every value > 0 and the ``genuine_star_filter`` root attribute.
        """
        with h5py.File(self.path, "r") as handle:
            provenance, transformations = self._metadata(handle)
            xyz, mass, ids = self._validate_datasets(handle)
            sft_ds = handle.get("stellar_formation_time")
            if sft_ds is not None and (not isinstance(sft_ds, h5py.Dataset) or sft_ds.ndim != 1
                                       or sft_ds.shape[0] != xyz.shape[0]):
                raise ValueError("stellar_formation_time must be an aligned (N,) dataset.")
            gsf = handle.attrs.get("genuine_star_filter")
            gsf = _text(gsf, "genuine_star_filter") if gsf is not None else None
            coordinate_chunks: list[np.ndarray] = []
            mass_chunks: list[np.ndarray] = []
            id_chunks: list[np.ndarray] = []
            for start in range(0, xyz.shape[0], self.chunk_rows):
                stop = min(start + self.chunk_rows, xyz.shape[0])
                x = np.asarray(xyz[start:stop], dtype=np.float64)
                m = np.asarray(mass[start:stop], dtype=np.float64)
                if not np.isfinite(x).all() or not np.isfinite(m).all():
                    raise ValueError(f"Non-finite coordinates or masses in rows {start}:{stop}.")
                if np.any(m <= 0):
                    raise ValueError(f"Non-positive particle mass in rows {start}:{stop}.")
                coordinate_chunks.append(x)
                mass_chunks.append(m)
                if ids is not None:
                    id_chunks.append(np.asarray(ids[start:stop]))
            catalog = CanonicalParticleCatalog(
                coordinates_physical_kpc=np.concatenate(coordinate_chunks),
                masses_msun=np.concatenate(mass_chunks),
                particle_type=_text(handle.attrs["particle_type"], "particle_type"),
                provenance=provenance,
                particle_ids=np.concatenate(id_chunks) if ids is not None else None,
                metadata={"transformations": transformations,
                          "wind_phase_excluded": int(handle.attrs.get("wind_phase_excluded", -1)),
                          "n_raw_particles": int(handle.attrs.get("n_raw_particles", -1))},
                stellar_formation_time=(np.asarray(sft_ds[:], dtype=np.float64) if sft_ds is not None else None),
                genuine_star_filter=gsf if sft_ds is not None else None,
            )
        catalog.validate(require_genuine_stars=require_genuine_stars)
        return catalog
