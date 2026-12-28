"""A/D. Data contract tests: npz convention, splits, HDF5 teacher reader."""
import numpy as np
import pytest

from galfold.geolift.contracts import Modality
from galfold.geolift.data import (GalaxyNpzDataset, batch_collate,
                                   verify_npz_convention)
from galfold.geolift.particle import (ParticleArraySource, ParticleBatch,
                                       RawTNGCutoutReader,
                                       volume_macro_particles)

import os as _os

NPZ_ROOT = _os.environ.get(
    "GALFOLD_NPZ_ROOT", "/home/z/my-project/tng_data/processed")


def _have_data():
    import os
    return os.path.isdir(NPZ_ROOT) and len(os.listdir(NPZ_ROOT)) > 0


def test_particle_batch_validation():
    coords = np.random.default_rng(0).normal(size=(50, 3))
    mass = np.full(50, 1e5)
    pb = ParticleBatch(coords, mass)
    pb.validate()
    with pytest.raises(AssertionError):
        ParticleBatch(coords[:5], mass).validate()


def test_macro_particles_from_volume():
    vol = np.zeros((8, 8, 8))
    vol[4, 4, 4] = 1e10
    pb = volume_macro_particles(vol, half_extent=16.0)
    assert pb.n_stars == 1
    assert pb.masses_msun[0] == 1e10
    assert "surrogate" in pb.source
    center = pb.coords_kpc[0]
    assert np.allclose(center, [2.0, 2.0, 2.0], atol=0.1)


def test_raw_tng_cutout_reader_filters_star_formation_time(tmp_path):
    import h5py
    h = 0.6774
    n = 30
    coords = np.zeros((n, 3)); coords[:, 0] = np.arange(n) * 10.0
    mass = np.full(n, 1e-6)
    sft = np.zeros(n); sft[:17] = 0.3  # 17 genuine stars, 13 wind particles
    p = tmp_path / "cutout.h5"
    with h5py.File(p, "w") as fh:
        g = fh.create_group("PartType4")
        g.create_dataset("Coordinates", data=coords)
        g.create_dataset("Masses", data=mass)
        g.create_dataset("GFM_StellarFormationTime", data=sft)
    reader = RawTNGCutoutReader(p, h=h)
    pb = reader.load()
    assert pb.n_stars == 17
    assert pb.formation_time_filtered == 13
    # units: x_kpc = value/h ; M_msun = value*1e10/h
    assert np.isclose(pb.coords_kpc[0, 0], 0.0)
    assert np.isclose(pb.masses_msun[0], 1e-6 * 1e10 / h)
    assert np.isclose(pb.coords_kpc[1, 0], 10.0 / h)


@pytest.mark.skipif(not _have_data(), reason="retained npz cohort not present")
class TestNpzDataset:
    def test_convention_verified(self):
        err = verify_npz_convention(__import__("pathlib").Path(
            sorted(__import__("glob").glob(f"{NPZ_ROOT}/*.npz"))[0]))
        assert err < 2e-4

    def test_dataset_modality_and_shape(self):
        ds = GalaxyNpzDataset(NPZ_ROOT, split="train", verify=True, max_files=24)
        s = ds[0]
        assert ds.modality_in is Modality.PROJECTED_SURFACE_MASS_2D
        assert ds.modality_out is Modality.STELLAR_MASS_DENSITY_3D
        assert s["images"].shape == (3, 1, 32, 32)
        assert s["views_mass"].shape == (3, 32, 32)
        assert s["volume"].shape == (32, 32, 32)
        assert float(s["volume"].sum()) > 0

    def test_splits_leakage_safe(self):
        ds = GalaxyNpzDataset(NPZ_ROOT, split="train", verify=False, max_files=64)
        rep = ds.leak_report()
        assert rep["overlap"] == 0
        sizes = ds.split_sizes()
        assert sum(sizes.values()) == rep["galaxies"]
        assert sizes["train"] > sizes["validation"]
        assert sizes["train"] > sizes["test"]

    def test_collate(self):
        ds = GalaxyNpzDataset(NPZ_ROOT, split="train", verify=False, max_files=16)
        b = batch_collate([ds[0], ds[1]])
        assert b["images"].shape[0] == 2
        assert b["subhalo_id"].shape[0] == 2
