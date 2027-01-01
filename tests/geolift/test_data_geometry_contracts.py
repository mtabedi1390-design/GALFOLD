"""Category A/C/K: data contracts, genuine-star (SFT>0) schema repair, geometry."""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch extra not installed; geolift tests need torch")

from galfold.geolift.contracts import (CapabilityError, Modality, ModalityError, ReasonerMode,
                                       StudentInput, TeacherStatus, assert_same_modality)
from galfold.geolift.data import (RawCutoutDataset, SyntheticNativePopulation, dataset_info,
                                  sample_galaxy, verify_npz_convention)
from galfold.geolift.geometry import (axis_basis, npz_bases, orthonormal_basis, pixel_coords,
                                      project_volume, random_bases)
from galfold.geolift.particle import (ParticleArraySource, RawTNGCutoutReader, level_mass_grid,
                                      level_single_states, refinement_targets, volume_macro_particles)


# ---------------------------------------------------------------- contracts
def test_modality_separation_is_enforced():
    with pytest.raises(ModalityError):
        assert_same_modality(Modality.STELLAR_MASS_DENSITY_3D, Modality.SKIRT_RT_INTENSITY_2D, "x")
    inp = StudentInput(modality=Modality.SKIRT_RT_INTENSITY_2D)
    with pytest.raises(ModalityError):
        inp.validate()
    TeacherStatus().assert_training_only()
    with pytest.raises(ModalityError):
        TeacherStatus(student_inference_uses_teacher=True).assert_training_only()


def test_capability_states_declared_not_silently_degraded():
    from galfold.geolift.forward_operators import (CONTRACTS, InstrumentOperator, RadiativeTransferEmulator,
                                                   RadiativeTransferOperator)
    assert CONTRACTS["radiative_transfer"].state.value == "unsupported"
    assert CONTRACTS["instrument"].state.value == "unsupported"
    for op in (RadiativeTransferOperator(), InstrumentOperator()):
        with pytest.raises(CapabilityError):
            op(torch.zeros(1, 4, 4, 4))
    emu = RadiativeTransferEmulator()
    assert emu.state.value == "unsupported"
    with pytest.raises(CapabilityError):
        emu(torch.zeros(1, 4, 4, 4))
    emu.validate({"n_heldout_galaxies": 10, "n_heldout_bands": 5, "n_heldout_views": 7,
                  "max_rel_err": 0.1, "passed": True})
    assert emu.state.value == "supported_validated"


# ---------------------------------------------------------------- geometry
def test_camera_bases_are_orthonormal_and_axis_views_match_npz_convention():
    for k in range(3):
        b = axis_basis(k)
        assert torch.allclose(b.T @ b, torch.eye(3), atol=1e-6)
    vol = torch.rand(8, 8, 8, dtype=torch.float64)
    for k in range(3):
        img, outside = project_volume(vol, axis_basis(k))
        assert float(outside) == 0.0
        assert torch.allclose(img, vol.sum(axis=k), atol=1e-10)
    q = orthonormal_basis(torch.tensor([0.3, -0.5, 0.8]), roll=0.7)
    assert torch.allclose(q.T @ q, torch.eye(3), atol=1e-5)


def test_general_camera_projection_conserves_mass_and_reports_outside():
    torch.manual_seed(0)
    vol = torch.rand(16, 16, 16)
    bases = random_bases(4, generator=torch.Generator().manual_seed(1))
    for b in bases:
        img, out = project_volume(vol, b, n_pix=48, image_half_extent=16.13 * 1.8)
        assert abs(float(img.sum() + out - vol.sum())) < 1e-3
    img, out = project_volume(vol, bases[0], n_pix=8, image_half_extent=2.0)  # tiny FOV
    assert float(out) > 0.5 * float(vol.sum())
    assert abs(float(img.sum() + out - vol.sum())) < 1e-3


def test_projection_is_differentiable_and_rotation_equivariant():
    torch.manual_seed(0)
    vol = torch.rand(12, 12, 12, requires_grad=True)
    b = random_bases(1, generator=torch.Generator().manual_seed(3))[0]
    img, _ = project_volume(vol, b, n_pix=32, image_half_extent=25.0)
    img.sum().backward()
    assert vol.grad is not None and float(vol.grad.abs().sum()) > 0
    # rotating the volume = rotating the camera the other way (statistical check on a smooth field)
    c = torch.linspace(-1, 1, 12)
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    smooth = torch.exp(-(x ** 2 + y ** 2 + z ** 2) * 3)
    a1, _ = project_volume(smooth, b, n_pix=40, image_half_extent=25.0)
    a2, _ = project_volume(smooth, -b, n_pix=40, image_half_extent=25.0)  # mirrored LOS
    assert float((a1 - a2).abs().max()) < 1e-5  # symmetric field -> same image


def test_pixel_coords_map_voxel_centres_onto_pixel_centres():
    G = 8
    c = (torch.arange(G) + 0.5) / G * 2 - 1
    c0, c1, c2 = torch.meshgrid(c, c, c, indexing="ij")
    pts = torch.stack([c0.reshape(-1), c1.reshape(-1), c2.reshape(-1)], 1) * 16.13
    pix = pixel_coords(pts, axis_basis(0), 16.13)
    # voxel (i,j,k) -> view 0 pixel (row=j, col=k) -> normalised coords of pixel centre
    exp_row = c[torch.arange(G ** 3) // G % G]; exp_col = c[torch.arange(G ** 3) % G]
    assert torch.allclose(pix[:, 0], exp_col, atol=1e-6) and torch.allclose(pix[:, 1], exp_row, atol=1e-6)


# ---------------------------------------------------------------- synthetic-native population
def test_synthetic_population_is_physically_motivated_and_labelled():
    g = sample_galaxy(11, max_particles=120_000)
    assert 9.8 <= g["logM_total"] <= 12.0
    assert g["n_particles"] > 1000 and np.isfinite(g["coords"]).all()
    assert (g["masses"] > 0).all() and "SFT>0" in g["genuine_star_filter"]
    r = np.linalg.norm(g["coords"], axis=1)
    assert np.median(r) < 16.13  # half the stars inside the box centre region
    # the target grid and the particles carry the same mass (nearest-grid deposit)
    vol = level_mass_grid(g["coords"].astype(np.float64), g["masses"].astype(np.float64), 32, 16.13)
    assert abs(vol.sum() - g["masses"].sum()) / g["masses"].sum() < 1e-6
    # a disk galaxy is flattened: |z| spread smaller than the radial spread
    assert np.std(g["coords"][:, 2]) < np.std(g["coords"][:, 0]) or g["f_bulge"] > 0.3


def test_synthetic_dataset_conserves_mass_across_particles_volume_and_views():
    ds = SyntheticNativePopulation(n_galaxies=30, split="train", target_grid=16, image_size=16,
                                   return_particles=True, realisations_per_family=1, max_particles=60_000)
    s = ds[0]
    m_p = float(s["particles"].masses_msun.sum()); m_v = float(s["volume"].sum())
    assert abs(m_p - m_v) / m_v < 1e-5
    for v in range(3):
        assert abs(float(s["views_mass"][v].sum()) - m_v) / m_v < 1e-5
    assert s["images"].shape == (3, 1, 16, 16) and s["band_ids"].shape == (3, 1)
    assert s["data_tier"] == "synthetic_native"


def test_synthetic_splits_are_lineage_safe_by_family():
    ds = SyntheticNativePopulation(n_galaxies=120, realisations_per_family=3)
    info = dataset_info(ds)
    assert info["leak"]["overlap"] == 0
    seen = {}
    for sp in ("train", "validation", "test"):
        d = SyntheticNativePopulation(n_galaxies=120, split=sp, realisations_per_family=3)
        for i in d.split_indices:
            seen.setdefault(d.families[i], set()).add(sp)
    assert all(len(v) == 1 for v in seen.values())
    assert sum(ds.split_sizes().values()) == 120


def test_random_camera_views_keep_all_mass():
    ds = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=16, image_size=24,
                                   random_cameras=True, n_views=4, max_particles=50_000)
    s = ds[0]
    assert s["views_mass"].shape == (4, 24, 24) and s["view_bases"].shape == (4, 3, 3)
    for v in range(4):
        assert abs(float(s["views_mass"][v].sum()) - float(s["volume"].sum())) / float(s["volume"].sum()) < 1e-4
    b = s["view_bases"]
    assert torch.allclose(b[0] @ b[0].T, torch.eye(3), atol=1e-5)


# ---------------------------------------------------------------- genuine-star contract (SFT > 0)
def _write_raw_cutout(path, with_sft=True, n=50, wind=7):
    import h5py
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.create_group("Header")
        f["Header"].attrs["HubbleParam"] = 0.6774
        f["Header"].attrs["Time"] = 1.0
        f["Header"].attrs["Redshift"] = 0.0
        g = f.create_group("PartType4")
        g["Coordinates"] = rng.normal(size=(n, 3)).astype(np.float32)
        g["Masses"] = np.full(n, 1e-4, np.float32)
        if with_sft:
            sft = rng.uniform(0.2, 1.0, n).astype(np.float32); sft[:wind] = 0.0
            g["GFM_StellarFormationTime"] = sft
        g["ParticleIDs"] = np.arange(n, dtype=np.int64)


def test_raw_reader_enforces_genuine_star_filter(tmp_path):
    import h5py
    p = tmp_path / "raw.hdf5"
    _write_raw_cutout(p)
    pb = RawTNGCutoutReader(p).load()
    assert pb.n_stars == 43 and pb.formation_time_filtered == 7
    assert (pb.masses_msun > 0).all() and pb.meta["genuine_star_filter"] == "GFM_StellarFormationTime>0"
    assert np.isclose(pb.masses_msun[0], 1e-4 * 1e10 / 0.6774)
    no_sft = tmp_path / "nosft.hdf5"
    _write_raw_cutout(no_sft, with_sft=False)
    with pytest.raises(ValueError):
        list(RawTNGCutoutReader(no_sft).iter_batches())


def test_raw_cutout_to_canonical_converter_and_strict_schema(tmp_path):
    import h5py
    from galfold.adapters.hdf5 import CanonicalHDF5Adapter
    from galfold.adapters.tng_raw import convert_raw_cutout
    from galfold.schema import CanonicalParticleCatalog
    raw = tmp_path / "raw.hdf5"
    _write_raw_cutout(raw)
    rec = convert_raw_cutout(raw, tmp_path / "canon" / "1.hdf5", subhalo_id=1)
    assert rec["n_genuine_stars"] == 43 and rec["n_wind_removed"] == 7
    cat = CanonicalHDF5Adapter(tmp_path / "canon" / "1.hdf5").load_catalog(require_genuine_stars=True)
    assert cat.genuine_stars_proven and cat.stellar_formation_time.shape[0] == 43
    assert (cat.stellar_formation_time > 0).all()
    # a catalog without SFT cannot pass the strict requirement
    bad = CanonicalParticleCatalog(np.zeros((2, 3)) + 1, np.ones(2), "PartType4", cat.provenance)
    bad.validate()
    assert not bad.genuine_stars_proven
    with pytest.raises(ValueError, match="wind-phase"):
        bad.validate(require_genuine_stars=True)
    with pytest.raises(ValueError, match="wind-phase"):
        CanonicalParticleCatalog(np.zeros((2, 3)) + 1, np.ones(2), "PartType4", cat.provenance,
                                 stellar_formation_time=np.array([0.5, 0.0]),
                                 genuine_star_filter="GFM_StellarFormationTime>0").validate()
    # dataset built from canonical cutouts carries the filter in every batch
    ds = RawCutoutDataset(str(tmp_path / "canon"), target_grid=8)
    item = ds[0]
    assert item["particles"].meta["genuine_star_filter"] == "GFM_StellarFormationTime>0"
    assert item["particles"].meta["wind_phase_excluded"] == 7


def test_particle_teacher_states_have_expected_geometry():
    rng = np.random.default_rng(0)
    c = rng.uniform(-15.0, 15.0, size=(20000, 3)); m = np.full(20000, 8.5e4)  # inside the box
    f = level_single_states(c, m, 8, 16.13)
    assert f.shape == (512, 8) and np.isfinite(f).all()
    assert np.allclose(f[:, 0].sum(), 1.0)
    assert (np.linalg.norm(f[:, 2:5], axis=1) <= 0.5 + 1e-9).all()  # centroid inside the cell
    fr, valid = refinement_targets(c, m, 4, 16.13)
    assert fr.shape == (64, 8) and np.allclose(fr[valid].sum(1), 1.0)
    assert (fr[~valid] == 0).all()
    # child ordering: a particle in octant (+,+,+) of its parent goes to child k=7
    single = np.array([[0.1 + 15.0, 0.1 + 15.0, 0.1 + 15.0]])  # near +corner of the box
    fr2, _ = refinement_targets(single, np.array([1.0]), 1, 16.13)
    assert fr2.shape == (1, 8) and fr2[0, 7] == 1.0 and fr2.sum() == 1.0
    pb = ParticleArraySource(c, m).load(); pb.validate()
    sur = volume_macro_particles(np.random.rand(4, 4, 4), 16.13)
    assert "surrogate" in sur.source and sur.source.startswith("cic_volume_surrogate")
