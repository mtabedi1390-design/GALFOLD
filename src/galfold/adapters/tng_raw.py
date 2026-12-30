"""Raw TNG subhalo cutout -> canonical stellar-particle catalog (HDF5 1.1.0).

This is the acquisition-side repair of the data contract: the canonical
catalog now *proves* that only genuine stars enter the stellar-mass target.

* reads ``PartType4`` fields ``Coordinates`` (ckpc/h), ``Masses`` (1e10 Msun/h),
  ``GFM_StellarFormationTime`` (scale factor) and optional ``ParticleIDs``;
* applies the genuine-star filter ``GFM_StellarFormationTime > 0`` and records
  how many wind-phase particles were removed;
* converts to physical units with the snapshot's ``HubbleParam``:
  ``x_kpc = x / h``, ``M_msun = m * 1e10 / h``;
* centres the catalog on the median genuine star (documented origin);
* writes a canonical HDF5 file (schema 1.1.0) with ``stellar_formation_time``
  and the ``genuine_star_filter`` root attribute.

A cutout without ``GFM_StellarFormationTime`` is rejected: a Coordinates +
Masses-only acquisition cannot establish the filter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from ..schema import (GENUINE_STAR_FILTER, SCHEMA_NAME, SCHEMA_VERSION, CosmologyMetadata,
                      Provenance)
from .hdf5 import COORDINATE_DATASET, MASS_DATASET, PARTICLE_ID_DATASET


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def convert_raw_cutout(raw_path, out_path, *, simulation: str = "TNG50-1", snapshot: int = 99,
                       subhalo_id: Optional[int] = None, centering: str = "median_genuine_star",
                       chunk_rows: int = 1 << 18) -> dict:
    raw_path, out_path = Path(raw_path), Path(out_path)
    with h5py.File(raw_path, "r") as fh:
        header = fh["Header"]
        h = float(header.attrs["HubbleParam"])
        a = float(header.attrs["Time"])
        z = float(header.attrs["Redshift"])
        grp = fh["PartType4"]
        if "GFM_StellarFormationTime" not in grp:
            raise ValueError("raw cutout lacks PartType4/GFM_StellarFormationTime: cannot enforce "
                             "the genuine-star filter; re-acquire with the SFT field")
        n_raw = int(grp["Coordinates"].shape[0])
        xs, ms, ss, ids = [], [], [], []
        removed = 0
        for start in range(0, n_raw, chunk_rows):
            stop = min(start + chunk_rows, n_raw)
            x = np.asarray(grp["Coordinates"][start:stop], np.float64)
            m = np.asarray(grp["Masses"][start:stop], np.float64)
            sft = np.asarray(grp["GFM_StellarFormationTime"][start:stop], np.float64)
            keep = sft > 0.0
            removed += int((~keep).sum())
            xs.append(x[keep]); ms.append(m[keep]); ss.append(sft[keep])
            if "ParticleIDs" in grp:
                ids.append(np.asarray(grp["ParticleIDs"][start:stop])[keep])
    x = np.concatenate(xs) / h
    m = np.concatenate(ms) * 1e10 / h
    sft = np.concatenate(ss)
    pid = np.concatenate(ids) if ids else None
    if x.shape[0] == 0:
        raise ValueError("no genuine stars (GFM_StellarFormationTime > 0) in the cutout")
    if centering == "median_genuine_star":
        origin = np.median(x, axis=0)
        x = x - origin
        origin_note = "median genuine-star position (physical kpc)"
    else:
        origin_note = "snapshot frame (no centring)"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as out:
        out.attrs["schema_name"] = SCHEMA_NAME
        out.attrs["schema_version"] = SCHEMA_VERSION
        out.attrs["genuine_star_filter"] = GENUINE_STAR_FILTER
        out.attrs["simulation"] = simulation
        out.attrs["run"] = simulation
        out.attrs["snapshot"] = int(snapshot)
        out.attrs["subhalo_id"] = int(subhalo_id if subhalo_id is not None else -1)
        out.attrs["source_coordinate_units"] = "ckpc/h"
        out.attrs["source_mass_units"] = "Msun/h"
        out.attrs["coordinate_origin"] = origin_note
        out.attrs["centering_method"] = centering
        out.attrs["scale_factor"] = a
        out.attrs["redshift"] = z
        out.attrs["hubble_parameter"] = h
        out.attrs["particle_type"] = "PartType4"
        out.attrs["wind_phase_excluded"] = int(removed)
        out.attrs["n_raw_particles"] = int(n_raw)
        out.attrs["transformations"] = json.dumps([
            f"filter:{GENUINE_STAR_FILTER}",
            f"units:x_kpc=x_ckpc_per_h/{h:.6f};M_msun=M_1e10Msun_per_h*1e10/{h:.6f}",
            f"center:{centering}",
        ])
        comp = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
        dx = out.create_dataset(COORDINATE_DATASET, data=x.astype(np.float64), **comp)
        dx.attrs["units"] = "physical_kpc"
        dm = out.create_dataset(MASS_DATASET, data=m.astype(np.float64), **comp)
        dm.attrs["units"] = "Msun"
        ds = out.create_dataset("stellar_formation_time", data=sft.astype(np.float64), **comp)
        ds.attrs["units"] = "scale_factor"
        if pid is not None:
            out.create_dataset(PARTICLE_ID_DATASET, data=pid.astype(np.int64), **comp)
    Provenance(simulation=simulation, run=simulation, snapshot=snapshot,
               subhalo_id=int(subhalo_id if subhalo_id is not None else -1),
               source_uri=str(raw_path.resolve()), source_sha256=_sha256(raw_path),
               source_coordinate_units="ckpc/h", source_mass_units="Msun/h",
               coordinate_origin=origin_note, centering_method=centering,
               transformations=(f"filter:{GENUINE_STAR_FILTER}",),
               cosmology=CosmologyMetadata(scale_factor=a, redshift=z, hubble_parameter=h)).validate()
    return {"n_raw": n_raw, "n_genuine_stars": int(x.shape[0]), "n_wind_removed": removed,
            "total_mass_msun": float(m.sum()), "h": h, "z": z, "out": str(out_path),
            "sha256": _sha256(out_path)}
