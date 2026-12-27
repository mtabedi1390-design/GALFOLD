"""Contract tests for the canonical Cohort-128 data layer.

These tests assert the *scientific* contract, not whatever the current implementation
happens to do:

* the committed split is consumed, never regenerated;
* the target is genuine-star mass only, on one fixed 80 kpc cube;
* the views come from published lines of sight, never from the galaxy itself;
* the model input is attenuated ``SDSS u,g,r,i,z`` intensity in ``MJy/sr``;
* normalization is fitted on the training partition only and is invertible;
* nothing from the target side can reach the input allowlist.

Everything here runs without the TNG archive, without credentials and without a GPU:
the archive and cutout are synthesised in a temporary directory.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "data"))

from galfold import cohort_contract as CC  # noqa: E402
import build_canonical_tensors as B  # noqa: E402

SPLIT = REPO / "docs" / "evidence" / "cohort128" / "split.json"
NATIVE = 800
STORED = B.IMAGE_SIZE


# --------------------------------------------------------------------- fixtures
def _write_fits(path: Path, array: np.ndarray, bunit: str) -> None:
    from astropy.io import fits

    fits.PrimaryHDU(np.asarray(array, dtype=np.float32)).writeto(path, overwrite=True)
    with fits.open(path, mode="update") as hdul:
        hdul[0].header["BUNIT"] = bunit


def synthetic_archive(root: Path, galaxy: str = "TNG000010", *,
                      skip: str | None = None, bad_unit: str | None = None,
                      extra_galaxy: bool = False, unrecognised: bool = False) -> Path:
    """An archive with the contracted 25 attenuated members plus realistic decoys.

    Each ``(view, band)`` carries a distinct constant, offset by a horizontal ramp, so
    band order, view identity and the image-plane transform are all observable.
    Dust-free, stellar-mass, FO/EO and non-SDSS members are present and must be ignored.
    """
    stage = root / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    column = np.arange(NATIVE, dtype=np.float32)[None, :]
    flat = np.broadcast_to(column, (NATIVE, NATIVE))

    def add(view: str, band: str, dust: str, value: float, bunit: str = "MJy/sr") -> None:
        if skip and f"{view}_{band}" == skip and dust == "attenuated":
            return
        name = f"{galaxy}_{view}_SDSS_{band}" + ("_nodust" if dust == "nodust" else "")
        image = np.broadcast_to(value + column, (NATIVE, NATIVE))
        _write_fits(stage / f"{name}.fits", image, bunit)

    for v_index, view in enumerate(CC.VIEWS):
        for b_index, band in enumerate(CC.BANDS):
            value = 100.0 * b_index + v_index
            add(view, band, "attenuated", value,
                bunit=bad_unit if (bad_unit and view == "O2" and band == "r") else "MJy/sr")
            add(view, band, "nodust", value + 5000.0)
        _write_fits(stage / f"{galaxy}_{view}_stellarmass.fits", 7.0 + flat, "Msun/pc2")

    for view in ("FO", "EO"):
        _write_fits(stage / f"{galaxy}_{view}_SDSS_g.fits", 9.0 + flat, "MJy/sr")
    _write_fits(stage / f"{galaxy}_O1_GALEX_FUV.fits", 11.0 + flat, "MJy/sr")
    _write_fits(stage / f"{galaxy}_O1_PACS_100.fits", 13.0 + flat, "MJy/sr")
    _write_fits(stage / f"{galaxy}_O1_gasmass.fits", 17.0 + flat, "Msun/pc2")
    (stage / "README.txt").write_text("archive readme\n")
    if extra_galaxy:
        _write_fits(stage / "TNG999999_O1_SDSS_u.fits", 3.0 + flat, "MJy/sr")
    if unrecognised:
        _write_fits(stage / f"{galaxy}_O1_mystery_layer.fits", 1.0 + flat, "Msun/pc2")

    out = root / "atlas.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for path in sorted(stage.iterdir()):
            tar.add(path, arcname=path.name)
    return out


def synthetic_cutout(root: Path, *, wind_only: bool = False) -> Path:
    import h5py

    path = root / "cutout.hdf5"
    with h5py.File(path, "w") as handle:
        header = handle.create_group("Header")
        header.attrs["HubbleParam"] = 0.6774
        header.attrs["Time"] = 1.0
        header.attrs["BoxSize"] = 35000.0
        header.attrs["Mass_Unit"] = 1e10
        group = handle.create_group("PartType4")
        coords = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 3.0], [200.0, 0.0, 0.0]])
        masses = np.array([1.0, 2.0, 4.0])
        sft = np.array([5.0, 8.0, 9.0]) if not wind_only else np.array([-1.0, -2.0, -3.0])
        group["Coordinates"] = coords
        group["Masses"] = masses
        group["GFM_StellarFormationTime"] = sft
        group["ParticleIDs"] = np.array([1, 2, 3], dtype=np.int64)
    return path


def header() -> dict:
    return {"HubbleParam": 0.6774, "Time": 1.0, "BoxSize": 35000.0, "Mass_Unit": 1e10}


# ------------------------------------------------------------------------ split
def test_split_matches_the_committed_contract():
    split = CC.load_canonical_split(SPLIT)
    assert {p: len(v) for p, v in split.partitions.items()} == {"train": 89, "val": 21, "test": 18}
    assert split.membership_sha256 == CC.SPLIT_SHA256
    assert split.seed == 2027
    assert len(split.all_ids) == len(set(split.all_ids)) == 128


def test_every_view_of_a_galaxy_resolves_to_one_partition():
    split = CC.load_canonical_split(SPLIT)
    for partition in ("train", "val", "test"):
        for sample in split.samples(partition, views=("O1", "O2", "O3", "O4", "O5")):
            assert split.partition_of(sample.galaxy_id) == partition
            assert sample.partition == partition
    with pytest.raises(CC.ContractError):
        split.samples("train", views=("FO",))


def test_reserved_camera_audit_galaxies_never_enter_a_partition():
    split = CC.load_canonical_split(SPLIT)
    assert set(split.all_ids) & set(CC.RESERVED_SUBHALO_IDS) == set()


def test_no_implicit_resplit_is_reachable():
    source = (REPO / "src" / "galfold" / "cohort_contract.py").read_text()
    assert "assign_splits" not in source
    assert "seed=2026" not in source
    import inspect

    assert "seed" not in inspect.signature(CC.load_canonical_split).parameters


@pytest.mark.parametrize("mutation", ["missing", "altered", "truncated", "wrong_checksum"])
def test_a_broken_split_fails_closed(tmp_path, mutation):
    payload = json.loads(SPLIT.read_text())
    path = tmp_path / "split.json"
    if mutation == "altered":
        payload["partitions"]["train"]["subhalo_ids"][0] = payload["partitions"]["test"][
            "subhalo_ids"][0]
        path.write_text(json.dumps(payload))
    elif mutation == "truncated":
        path.write_text(SPLIT.read_text()[:200])
    elif mutation == "wrong_checksum":
        payload["membership_sha256"] = "0" * 64
        path.write_text(json.dumps(payload))
    with pytest.raises(CC.ContractError):
        CC.load_canonical_split(path)


# -------------------------------------------------------------------- particles
def test_target_uses_genuine_stars_only_and_conserves_mass():
    coords = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 3.0], [3.0, 3.0, 3.0]])
    masses = np.array([1.0, 2.0, 1000.0])   # the heavy one is a wind particle
    sft = np.array([5.0, 8.0, -1.5])
    out = B.tensorise_particles(coords, masses, sft, np.array([1, 2, 3]),
                                header(), np.zeros(3))
    mass_unit, h = 1e10, 0.6774
    genuine_mass = (1.0 + 2.0) * mass_unit / h
    wind_mass = 1000.0 * mass_unit / h
    assert out["populations"]["n_genuine"] == 2
    assert out["populations"]["n_wind"] == 1
    assert out["populations"]["excluded_wind_from_target"] is True
    assert out["populations"]["genuine_mass_msun"] == pytest.approx(genuine_mass)
    assert out["populations"]["wind_mass_msun"] == pytest.approx(wind_mass)
    cube = out["volume"]
    assert cube.shape == (CC.TARGET_CONTRACT.n_vox,) * 3
    # the wind particle sits at the exact centre and must not appear there
    assert float(cube.sum()) == pytest.approx(genuine_mass, rel=1e-9)
    assert out["target_diagnostics"]["renormalised"] is False
    assert abs(out["target_diagnostics"]["relative_conservation_residual"]) < 1e-12


def test_target_uses_current_masses_and_header_units():
    coords = np.zeros((1, 3))
    masses = np.array([2.0])
    sft = np.array([6.0])
    out = B.tensorise_particles(coords, masses, sft, np.array([7]), header(), np.zeros(3))
    assert out["units"]["mass_unit_msun"] == 1e10
    assert out["populations"]["genuine_mass_msun"] == pytest.approx(2e10 / 0.6774)


def test_all_wind_cutout_is_refused():
    with pytest.raises(CC.ContractError):
        B.tensorise_particles(np.zeros((1, 3)), np.array([1.0]), np.array([-1.0]),
                              np.array([1]), header(), np.zeros(3))


def test_domain_is_fixed_and_out_of_box_mass_is_reported_not_folded():
    half = CC.TARGET_CONTRACT.extent_kpc / 2.0
    coords = np.array([[0.0, 0.0, 0.0], [half + 20.0, 0.0, 0.0]])
    masses = np.array([1.0, 1.0])
    out = B.tensorise_particles(coords, masses, np.array([5.0, 5.0]),
                                np.array([1, 2]), header(), np.zeros(3))
    diag = out["target_diagnostics"]
    mass = 1e10 / 0.6774
    assert diag["n_particles_out_of_domain"] == 1
    assert diag["out_of_domain_mass_msun"] == pytest.approx(mass)
    assert float(out["volume"].sum()) == pytest.approx(mass, rel=1e-9)
    # an adaptive box would have grown to include the second particle
    assert out["volume"].shape == (CC.TARGET_CONTRACT.n_vox,) * 3


def test_boundary_particles_are_deposited_conservatively():
    """A particle whose CIC stencil crosses a face must not leak mass out of the cube."""
    half = CC.TARGET_CONTRACT.extent_kpc / 2.0
    h = header()["HubbleParam"]                       # coords are comoving ckpc/h
    coords = np.array([[half, 0.0, 0.0], [-half, half, -half], [0.0, 0.0, 0.0]]) * h
    masses = np.array([1.0, 1.0, 1.0])
    out = B.tensorise_particles(coords, masses, np.array([5.0, 5.0, 5.0]),
                                np.array([1, 2, 3]), header(), np.zeros(3))
    diag = out["target_diagnostics"]
    assert diag["n_particles_in_domain"] == 3
    assert abs(diag["relative_conservation_residual"]) < 1e-12
    assert float(out["volume"].sum()) == pytest.approx(diag["in_domain_mass_msun"], rel=1e-12)
    assert out["volume"].shape == (CC.TARGET_CONTRACT.n_vox,) * 3


def test_voxelisation_is_deterministic_and_periodic():
    coords = np.array([[0.0, 0.0, 0.0], [4.0, 1.0, -2.0]])
    masses = np.array([1.0, 3.0])
    sft = np.array([5.0, 7.0])
    ids = np.array([1, 2])
    a = B.tensorise_particles(coords, masses, sft, ids, header(), np.zeros(3))["volume"]
    b = B.tensorise_particles(coords, masses, sft, ids, header(), np.zeros(3))["volume"]
    assert np.array_equal(a, b)

    # periodic wrap: a coordinate displaced by a full box period is the same particle.
    # Coordinates and SubhaloPos are comoving ckpc/h, so rel_kpc = (coord - pos) * a / h.
    h, box_ckpch = 0.6774, 35000.0
    origin = np.array([-4.0 * h, 0.0, 0.0])          # rel = +4 kpc from the centre
    direct = B.tensorise_particles(np.array([[0.0, 0.0, 0.0]]), np.array([2.0]),
                                   np.array([5.0]), np.array([1]), header(),
                                   origin)["volume"]
    displaced = B.tensorise_particles(np.array([[box_ckpch, 0.0, 0.0]]), np.array([2.0]),
                                      np.array([5.0]), np.array([1]), header(),
                                      origin)["volume"]
    assert np.allclose(direct, displaced, rtol=1e-6, atol=1e-9)
    assert float(direct.sum()) == pytest.approx(1e10 * 2.0 / h, rel=1e-9)


# ----------------------------------------------------------------------- images
def test_archive_ingestion_applies_the_frozen_transform_exactly_once(tmp_path):
    archive = synthetic_archive(tmp_path)
    with tarfile.open(archive, "r:gz") as tar:
        images, info = B.tensorise_images(tar)

    assert sorted(images) == list(CC.VIEWS)
    for view, stack in images.items():
        assert stack.shape == (len(CC.BANDS), STORED, STORED)
        assert stack.dtype == np.float32

    # band order: channel k is SDSS u,g,r,i,z in that order
    means = [float(images["O1"][k].mean()) for k in range(len(CC.BANDS))]
    assert means == sorted(means) and len(set(means)) == len(means)

    # view identity: the five views are distinct images of the same galaxy
    assert len({images[v].tobytes() for v in CC.VIEWS}) == len(CC.VIEWS)

    # dust: the attenuated member is the input, never the dust-free one
    assert means[0] < 1000.0  # nodust members are +5000 and would blow this up
    assert info["dust_treatment"] == "attenuated"

    # the transform is the frozen x-mirror applied once, at ingestion
    native = np.broadcast_to(np.arange(NATIVE, dtype=np.float64), (NATIVE, NATIVE))
    expected = native.reshape(
        STORED, NATIVE // STORED, STORED, NATIVE // STORED).mean(axis=(1, 3))[:, ::-1]
    assert np.allclose(images["O1"][0], expected, atol=1e-4)
    assert np.array_equal(np.asarray(CC.FROZEN_IMAGE_MATRIX), np.array([[-1, 0], [0, 1]]))
    assert np.asarray(CC.FROZEN_IMAGE_MATRIX).shape == (2, 2), (
        "the frozen transform is an image-plane 2x2 operation, never a 3D basis")


def test_physical_targets_in_the_archive_are_classified_and_never_inputs(tmp_path):
    archive = synthetic_archive(tmp_path)
    with tarfile.open(archive, "r:gz") as tar:
        names = [m.name for m in tar.getmembers()]
    audit = CC.audit_member_inventory(names)
    assert audit["clean"] and audit["complete"]
    assert audit["missing_input_cells"] == []
    assert audit["canonical_input_members"] == 25
    assert audit["counts_by_category"]["diagnostic_reference"] == 5
    assert audit["counts_by_category"]["optical_unsupported_view"] == 2
    assert audit["counts_by_category"]["auxiliary_filter_unsupported"] == 2
    assert audit["counts_by_category"]["physical_map_unsupported"] == 1
    for entry in audit["members"]:
        if entry["category"] in ("canonical_input", "diagnostic_dustfree",
                                 "auxiliary_filter_unsupported"):
            assert "stellarmass" not in entry["member"]


def test_a_wrong_unit_in_a_member_is_refused(tmp_path):
    archive = synthetic_archive(tmp_path, bad_unit="erg/s/cm2/A")
    with tarfile.open(archive, "r:gz") as tar:
        with pytest.raises(CC.ContractError):
            B.tensorise_images(tar)


def test_a_missing_member_is_never_substituted(tmp_path):
    archive = synthetic_archive(tmp_path, skip="O3_z")
    with tarfile.open(archive, "r:gz") as tar:
        with pytest.raises(CC.ContractError):
            B.tensorise_images(tar)


def test_archive_mixing_two_galaxies_is_refused(tmp_path):
    archive = synthetic_archive(tmp_path, extra_galaxy=True)
    with tarfile.open(archive, "r:gz") as tar:
        with pytest.raises(CC.ContractError):
            B.tensorise_images(tar)


def test_an_unrecognised_member_blocks_the_build(tmp_path):
    archive = synthetic_archive(tmp_path, unrecognised=True)
    with tarfile.open(archive, "r:gz") as tar:
        with pytest.raises(CC.ContractError):
            B.tensorise_images(tar)


# ------------------------------------------------------------------ camera/view
def test_views_come_from_published_angles_not_from_the_galaxy():
    contract = CC.view_contract()
    assert sorted(contract) == list(CC.VIEWS)
    for view, entry in contract.items():
        theta, phi = CC.PUBLISHED_ANGLES[view]
        assert entry["published_theta_deg"] == pytest.approx(theta)
        assert entry["published_phi_deg"] == pytest.approx(phi)
        expected = np.array([np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi)),
                             np.sin(np.deg2rad(theta)) * np.sin(np.deg2rad(phi)),
                             np.cos(np.deg2rad(theta))])
        assert np.allclose(entry["los_unit"], expected, atol=1e-6)
        assert entry["geometry_verified"] is False
        assert entry["unresolved"], "unresolved view components must stay declared"
        assert entry["image_plane_transform"] == [[-1, 0], [0, 1]]
        assert entry["roll_deg"] == CC.PHASE1_CALIBRATION[view]["roll_deg"]


def test_view_math_has_no_angular_momentum_oracle():
    assert not np.allclose(CC.los_from_angles(*CC.PUBLISHED_ANGLES["O4"]),
                           -CC.los_from_angles(*CC.PUBLISHED_ANGLES["O4"]))
    assert np.allclose(CC.los_from_angles(*CC.PUBLISHED_ANGLES["O5"]),
                       -CC.los_from_angles(*CC.PUBLISHED_ANGLES["O4"]), atol=1e-9)
    source = (REPO / "src" / "galfold" / "cohort_contract.py").read_text()
    for forbidden in ("angular_momentum", "rotation_for_view", "principal_axis",
                      "spin_axis"):
        assert forbidden not in source
    import inspect

    for name in ("los_from_angles", "image_basis", "view_contract"):
        params = inspect.signature(getattr(CC, name)).parameters
        assert not {"coords", "masses", "particles", "image"} & set(params)


def test_the_loader_does_not_reach_the_legacy_oracle():
    source = (REPO / "scripts" / "data" / "build_canonical_tensors.py").read_text()
    assert "galfold.dr2" not in source
    assert "angular_momentum_frame" not in source
    assert "rotation_for_view" not in source


# ---------------------------------------------------------------- normalization
def _band_images(scale: float, offset: float = 0.0) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for band in CC.BANDS:
        base = np.abs(rng.normal(scale, scale / 3.0, size=(3, 32, 32))) + offset
        out[band] = [base[0], base[1], base[2]]
    return out


def test_normalization_is_fitted_on_training_partitions_only():
    normalization = CC.fit_normalization(_band_images(10.0))
    assert normalization.fit_partitions == ("train",)
    assert normalization.source_split_sha256 == CC.SPLIT_SHA256
    assert normalization.version == CC.PREPROCESSING_VERSION
    assert set(normalization.bands) == set(CC.BANDS)
    assert all(v > 0 for v in normalization.scale_mjy_sr.values())


def test_normalization_recomputation_is_stable_and_isolated():
    train = _band_images(10.0)
    first = CC.fit_normalization(train).as_dict()
    second = CC.fit_normalization(train).as_dict()
    assert first == second
    # held-out data cannot move the training statistics: they are not passed in at all
    held_out = _band_images(1e6, offset=5e5)
    assert CC.fit_normalization(train).as_dict() == first
    assert float(np.mean(held_out["u"])) > float(np.mean(train["u"]))


def test_normalization_handles_zeros_and_negatives_and_is_invertible():
    images = np.zeros((len(CC.BANDS), 8, 8), dtype=np.float32)
    images[0] = -3.0
    images[1] = 0.0
    images[2] = 1e-8
    images[3] = 5.0
    images[4] = 1e6
    fitted = {band: [images[i]] for i, band in enumerate(CC.BANDS)}
    normalization = CC.fit_normalization(fitted)
    normalized = normalization.apply(images)
    assert np.isfinite(normalized).all()
    recovered = normalization.invert(normalized)
    assert np.allclose(recovered, images, rtol=1e-5, atol=1e-6)


def test_normalization_is_not_per_image_self_normalisation():
    normalization = CC.fit_normalization(_band_images(10.0))
    bright = np.full((len(CC.BANDS), 16, 16), 100.0, dtype=np.float32)
    faint = np.full((len(CC.BANDS), 16, 16), 1.0, dtype=np.float32)
    a = normalization.apply(bright)
    b = normalization.apply(faint)
    assert abs(float(a.mean()) - float(b.mean())) > 0.1, (
        "a per-image self-normalisation would map both images to the same mean")


@pytest.mark.parametrize("mutation", ["missing", "wrong_split", "wrong_partitions"])
def test_normalization_artifact_fails_closed(tmp_path, mutation):
    payload = CC.fit_normalization(_band_images(10.0)).as_dict()
    path = tmp_path / "normalization.json"
    if mutation == "missing":
        pass
    elif mutation == "wrong_split":
        payload["source_split_sha256"] = "f" * 64
        path.write_text(json.dumps(payload))
    else:
        payload["fit_partitions"] = ["train", "val"]
        path.write_text(json.dumps(payload))
    with pytest.raises(CC.ContractError):
        CC.load_normalization(path)


# ------------------------------------------------------------------ tensor dataset
def _dataset(tmp_path) -> Path:
    """A tiny canonical dataset written directly against the declared schema."""
    root = tmp_path / "dataset"
    (root / "galaxies").mkdir(parents=True)
    split = CC.load_canonical_split(SPLIT)
    normalizer = CC.fit_normalization(_band_images(10.0))
    (root / "normalization.json").write_text(json.dumps(normalizer.as_dict()))
    rng = np.random.default_rng(3)
    for partition in ("train", "val", "test"):
        sid = split.partitions[partition][0]
        arrays = {f"images_{view}": np.abs(rng.normal(5, 1, (5, 100, 100))).astype(np.float32)
                  for view in CC.VIEWS}
        arrays["target"] = np.abs(rng.normal(0, 1e6, (64, 64, 64))).astype(np.float32)
        meta = {"galaxy_id": sid, "partition": partition, "snapshot": CC.SNAPSHOT,
                "tensor_sha256": "test-fixture"}
        np.savez_compressed(root / "galaxies" / f"{sid}.npz",
                            meta=np.array(json.dumps(meta)), **arrays)
    manifest = {
        "schema": CC.TENSOR_SCHEMA_VERSION,
        "data_contract_version": CC.DATA_CONTRACT_VERSION,
        "target_contract": CC.TARGET_CONTRACT.as_dict(),
        "split_membership_sha256": split.membership_sha256,
        "split_source": str(SPLIT),
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    return root


def test_dataset_round_trip_preserves_identity_shape_and_dtype(tmp_path):
    root = _dataset(tmp_path)
    dataset = CC.CanonicalDataset(root)
    for partition in ("train", "val", "test"):
        sample = dataset.load(dataset.samples(partition)[0].galaxy_id, partition=partition)
        assert sorted(sample.input_images) == list(CC.VIEWS)
        assert all(a.dtype == np.float32 and a.shape == (5, 100, 100)
                   for a in sample.input_images.values())
        assert sample.target_mass.shape == (64, 64, 64)
        assert sample.target_mass.dtype == np.float32
        normalised = dataset.model_input(sample, "O1")
        assert normalised.shape == (5, 100, 100) and np.isfinite(normalised).all()
        assert np.array_equal(dataset.model_input(sample, "O1"),
                              dataset.model_input(sample, "O1"))


def test_dataset_refuses_a_wrong_partition_or_missing_galaxy(tmp_path):
    root = _dataset(tmp_path)
    dataset = CC.CanonicalDataset(root)
    train_id = dataset.samples("train")[0].galaxy_id
    with pytest.raises(CC.ContractError):
        dataset.load(train_id, partition="test")
    with pytest.raises(CC.ContractError):
        dataset.load(999_999)


@pytest.mark.parametrize("mutation", ["wrong_contract", "wrong_split", "wrong_domain",
                                      "no_normalization", "no_manifest"])
def test_dataset_refuses_a_manifest_that_breaks_the_contract(tmp_path, mutation):
    root = _dataset(tmp_path)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if mutation == "wrong_contract":
        manifest["data_contract_version"] = "cohort128-data/v0"
        (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    elif mutation == "wrong_split":
        manifest["split_membership_sha256"] = "a" * 64
        (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    elif mutation == "wrong_domain":
        manifest["target_contract"]["extent_kpc"] = 40.0
        (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    elif mutation == "no_normalization":
        (root / "normalization.json").unlink()
    else:
        (root / "dataset_manifest.json").unlink()
    with pytest.raises(CC.ContractError):
        CC.CanonicalDataset(root)


# ----------------------------------------------------------------------- leakage
def test_model_input_allowlist_is_closed_and_excludes_targets():
    assert len(CC.INPUT_ALLOWLIST) == 25
    assert len(set(CC.INPUT_ALLOWLIST)) == 25
    assert set(CC.INPUT_ALLOWLIST) == {f"{v}_SDSS_{b}" for v in CC.VIEWS for b in CC.BANDS}
    for entry in CC.INPUT_ALLOWLIST:
        assert "nodust" not in entry
        view = entry.split("_")[0]
        assert view in CC.VIEWS
        assert not any(token in entry for token in CC.FORBIDDEN_INPUT_TOKENS)
        assert "FO" not in entry and "EO" not in entry


def test_committed_archive_inventory_contains_no_ambiguous_unknown_bucket():
    """Every member class in the committed evidence maps to an explicit category.

    The forensic records grouped 237 members per archive under ``unknown`` because the old
    indexer only recognised FO/EO. The contract replaces that bucket with an exhaustive
    classifier; this test proves the *names* that landed in it are now resolved, using the
    documented naming scheme, and that no ``unknown`` product can be an input.
    """
    representatives = [
        "TNG000010_O1_SDSS_g.fits",        # legacy 'unknown', now canonical_input
        "TNG000010_O3_SDSS_z_nodust.fits",  # legacy 'unknown', now diagnostic
        "TNG000010_O1_GALEX_FUV.fits",      # legacy 'unknown', now explicit auxiliary
        "TNG000010_O2_PACS_160.fits",
        "TNG000010_FO_SDSS_r.fits",         # legacy input view, now excluded
        "TNG000010_EO_SDSS_i.fits",
        "TNG000010_O1_stellarmass.fits",
        "TNG000010_O1_gasmass.fits",
        "TNG000010_O1_SDSS_g_nodust.fits",
    ]
    for name in representatives:
        result = CC.classify_member(name)
        assert result["category"] != "unrecognised" and result["reason"]

    products = set()
    for record in sorted((REPO / "docs" / "evidence" / "cohort128" / "galaxies").glob("*.json")):
        payload = json.loads(record.read_text())
        classes = (payload.get("dr2") or {}).get("member_classes") or {}
        assert sum(classes.values()) == 294
        products |= {key.split("|")[0] for key in classes}
    assert products <= {"broadband_intensity", "stellar_mass_map", "unknown"}
    # nothing from the recorded target/diagnostic products can be an input
    for entry in CC.INPUT_ALLOWLIST:
        assert "stellar_mass_map" not in entry and "unknown" not in entry


def test_intensity_and_mass_units_stay_distinct():
    assert CC.INTENSITY_UNIT == "MJy/sr"
    assert CC.TARGET_CONTRACT.unit == "Msun"
    assert CC.TARGET_CONTRACT.quantity == "stellar_mass_per_voxel"
    assert CC.TARGET_CONTRACT.voxel_volume_kpc3 == pytest.approx(1.25 ** 3)
    source = (REPO / "scripts" / "data" / "build_canonical_tensors.py").read_text()
    assert "pixel_area" not in source, (
        "intensity must never be converted into a mass surface density by the loader")
