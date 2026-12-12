import hashlib
import json

import h5py
import numpy as np
import pytest

from galfold.adapters.hdf5 import CanonicalHDF5Adapter
from galfold.schema import SCHEMA_NAME, SCHEMA_VERSION


def write_catalog(path, *, n=5, root_overrides=None, coord_units="physical_kpc", mass_units="Msun", bad_mass=None):
    attrs = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "simulation": "TNG50-1",
        "run": "TNG50-1",
        "snapshot": 99,
        "subhalo_id": 503987,
        "particle_type": "PartType4",
        "source_coordinate_units": "ckpc/h",
        "source_mass_units": "Msun/h",
        "coordinate_origin": "subhalo_catalog_center",
        "centering_method": "subtract catalog center; convert with a/h",
        "transformations": json.dumps(["subtract_center", "ckpc/h_to_physical_kpc"]),
        "scale_factor": 1.0,
        "redshift": 0.0,
        "hubble_parameter": 0.6774,
    }
    attrs.update(root_overrides or {})
    xyz = np.arange(n * 3, dtype=np.float64).reshape(n, 3)
    mass = np.ones(n, dtype=np.float64) if bad_mass is None else np.asarray(bad_mass, dtype=np.float64)
    with h5py.File(path, "w") as handle:
        for key, value in attrs.items():
            handle.attrs[key] = value
        coord = handle.create_dataset("Coordinates_physical_kpc", data=xyz, chunks=(2, 3))
        coord.attrs["units"] = coord_units
        mass_ds = handle.create_dataset("Masses_Msun", data=mass, chunks=(2,))
        mass_ds.attrs["units"] = mass_units
        handle.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.uint64), chunks=(2,))
    return xyz, mass


def test_adapter_reads_only_aligned_chunks_and_builds_catalog(tmp_path):
    path = tmp_path / "catalog.h5"
    xyz, mass = write_catalog(path)
    adapter = CanonicalHDF5Adapter(path, chunk_rows=2)

    chunks = list(adapter.iter_chunks())
    assert [len(x) for x, _, _ in chunks] == [2, 2, 1]
    assert np.array_equal(np.concatenate([x for x, _, _ in chunks]), xyz)
    assert sum(len(m) for _, m, _ in chunks) == len(mass)

    catalog = adapter.load_catalog()
    assert catalog.particle_count == len(mass)
    assert catalog.total_mass_msun == pytest.approx(float(mass.sum()))
    assert catalog.provenance.simulation == "TNG50-1"
    assert catalog.provenance.cosmology.hubble_parameter == pytest.approx(0.6774)
    assert len(catalog.provenance.source_sha256) == 64
    assert np.array_equal(catalog.particle_ids, np.arange(len(mass)))
    catalog.validate()


def test_adapter_fails_closed_for_missing_metadata_and_wrong_units(tmp_path):
    missing = tmp_path / "missing.h5"
    write_catalog(missing, root_overrides={"simulation": ""})
    with pytest.raises(ValueError, match="simulation"):
        CanonicalHDF5Adapter(missing).load_catalog()

    wrong = tmp_path / "wrong-units.h5"
    write_catalog(wrong, coord_units="ckpc/h")
    with pytest.raises(ValueError, match="units"):
        CanonicalHDF5Adapter(wrong).load_catalog()


def test_adapter_rejects_missing_attributes_unaligned_ids_and_nonpositive_masses(tmp_path):
    no_provenance = tmp_path / "no-provenance.h5"
    write_catalog(no_provenance)
    with h5py.File(no_provenance, "r+") as handle:
        del handle.attrs["transformations"]
    with pytest.raises(ValueError, match="transformations"):
        CanonicalHDF5Adapter(no_provenance).load_catalog()

    bad_mass = tmp_path / "bad-mass.h5"
    write_catalog(bad_mass, bad_mass=[1, 1, 0, 1, 1])
    with pytest.raises(ValueError, match="Non-positive"):
        list(CanonicalHDF5Adapter(bad_mass, chunk_rows=2).iter_chunks())


def test_adapter_does_not_modify_input_file(tmp_path):
    path = tmp_path / "immutable.h5"
    write_catalog(path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    CanonicalHDF5Adapter(path, chunk_rows=2).load_catalog()
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    assert before == after


def test_adapter_requires_aligned_coordinates_masses_and_ids(tmp_path):
    path = tmp_path / "unaligned.h5"
    write_catalog(path)
    with h5py.File(path, "r+") as handle:
        del handle["ParticleIDs"]
        handle.create_dataset("ParticleIDs", data=np.arange(4))
    with pytest.raises(ValueError, match="aligned"):
        CanonicalHDF5Adapter(path).load_catalog()


@pytest.mark.parametrize(
    "raw_transformations",
    [
        json.dumps([1, "subtract_center"]),
        json.dumps({"step": "subtract_center"}),
        json.dumps([""]),
    ],
)
def test_adapter_rejects_malformed_transformations_metadata(tmp_path, raw_transformations):
    path = tmp_path / "bad-transformations.h5"
    write_catalog(path, root_overrides={"transformations": raw_transformations})
    with pytest.raises(ValueError, match="transformations"):
        CanonicalHDF5Adapter(path).load_catalog()
