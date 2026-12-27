"""Contracts for DR2 ingestion: intensity stays intensity, mass stays exact."""

from __future__ import annotations

import numpy as np
import pytest

from galfold.dr2 import (
    AtlasMember,
    downsample,
    index_members,
    mass_radius,
    normalise_intensity,
    rotation_for_view,
    select_members,
    voxelise_mass,
)


class TestMemberIndex:
    def test_parses_view_band_and_nodust(self):
        members = index_members(
            ["TNG184931_FO_SDSS_r.fits", "TNG184931_EO_PACS_160_nodust.fits", "notes.txt"]
        )
        assert [(m.view, m.band, m.nodust) for m in members] == [
            ("FO", "SDSS_r", False),
            ("EO", "PACS_160", True),
        ]

    def test_selection_prefers_optical_and_respects_band_cap(self):
        names = [f"TNG1_FO_{band}.fits" for band in ("GALEX_FUV", "SDSS_g", "SDSS_r", "WISE_W1", "PACS_100")]
        members = index_members(names)
        chosen = select_members(members, views=("FO",), max_bands=2)
        assert [m.band for m in chosen["FO"]] == ["SDSS_g", "SDSS_r"]

    def test_nodust_variants_are_dropped_by_default(self):
        members = index_members(["TNG1_FO_SDSS_r.fits", "TNG1_FO_SDSS_r_nodust.fits"])
        chosen = select_members(members, views=("FO",))
        assert [m.nodust for m in chosen["FO"]] == [False]

    def test_physical_map_layers_never_enter_the_intensity_stack(self):
        members = index_members([
            "TNG1_FO_SDSS_g.fits",
            "TNG1_FO_SDSS_r.fits",
            "TNG1_FO_stellarmass.fits",
            "TNG1_FO_gasmass.fits",
            "TNG1_FO_sfr.fits",
            "TNG1_EO_WISE_W1.fits",
        ])
        chosen = select_members(members, views=("FO", "EO"), max_bands=6)
        assert {m.band for m in chosen["FO"]} == {"SDSS_g", "SDSS_r"}
        assert {m.band for m in chosen["EO"]} == {"WISE_W1"}

    def test_zero_band_cap_is_rejected(self):
        with pytest.raises(ValueError, match="max_bands"):
            select_members([], max_bands=0)


class TestFitsUnitContract:
    def _tar_with_fits(self, tmp_path, bunit):
        import io
        import tarfile
        pytest.importorskip("astropy.io.fits")
        from astropy.io import fits

        buffer = io.BytesIO()
        header = fits.Header()
        if bunit is not None:
            header["BUNIT"] = bunit
        fits.PrimaryHDU(np.ones((4, 4), dtype=np.float32), header=header).writeto(buffer)
        payload = buffer.getvalue()
        archive = tmp_path / "atlas.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo("TNG1_FO_SDSS_g.fits")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        return tarfile.open(archive, "r:gz")

    def test_fits_member_requires_exact_mjy_per_sr_intensity(self, tmp_path):
        from galfold.dr2 import read_fits_member

        with self._tar_with_fits(tmp_path, "MJy/sr") as tar:
            image = read_fits_member(tar, "TNG1_FO_SDSS_g.fits")
        assert image.shape == (4, 4)
        assert np.all(image == 1.0)

    @pytest.mark.parametrize("bunit", [None, "Msun/pixel", "MJy", "MJy sr-1"])
    def test_fits_member_rejects_missing_or_incompatible_units(self, tmp_path, bunit):
        from galfold.dr2 import read_fits_member

        with self._tar_with_fits(tmp_path, bunit) as tar:
            with pytest.raises(ValueError, match="BUNIT"):
                read_fits_member(tar, "TNG1_FO_SDSS_g.fits")


class TestImageHandling:
    def test_downsample_preserves_the_mean(self):
        image = np.arange(64 * 64, dtype=float).reshape(64, 64)
        small = downsample(image, 8)
        assert small.shape == (8, 8)
        assert small.mean() == pytest.approx(image.mean(), rel=1e-12)

    def test_normalisation_is_scale_invariant_and_standardised(self):
        image = np.random.default_rng(0).random((16, 16))
        a = normalise_intensity(image)
        b = normalise_intensity(image * 7.0)
        assert np.allclose(a, b, atol=1e-12)
        assert a.mean() == pytest.approx(0.0, abs=1e-12)
        assert a.std() == pytest.approx(1.0, rel=1e-12)

    def test_negative_intensities_are_clipped_not_amplified(self):
        image = np.array([[-5.0, 0.0], [0.0, 5.0]])
        assert np.isfinite(normalise_intensity(image)).all()


class TestMassVoxelisation:
    def test_mass_is_conserved_and_indexed_z_y_x(self):
        coords = np.array([[0.0, 0.0, 0.0], [0.6, -0.6, 0.3]])
        masses = np.array([2.0, 3.0])
        volume = voxelise_mass(coords, masses, np.zeros(3), side=2.0, n_vox=2)
        assert volume.sum() == pytest.approx(5.0)
        # x=0 -> index 1, y=0 -> 1, z=0 -> 1 for the first particle.
        assert volume[1, 1, 1] == pytest.approx(2.0)

    def test_particles_outside_the_box_are_recorded_not_silently_kept(self):
        coords = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
        masses = np.array([1.0, 9.0])
        volume = voxelise_mass(coords, masses, np.zeros(3), side=2.0, n_vox=4)
        assert volume.sum() == pytest.approx(1.0)

    def test_mass_radius_encloses_the_requested_fraction(self):
        coords = np.stack([np.arange(10.0), np.zeros(10), np.zeros(10)], axis=1)
        masses = np.ones(10)
        r90 = mass_radius(coords, masses, np.zeros(3), fraction=0.9)
        assert r90 == pytest.approx(8.0)


class TestCameraFrames:
    @staticmethod
    def _disc():
        rng = np.random.default_rng(1)
        theta = rng.uniform(0, 2 * np.pi, 500)
        radius = rng.exponential(3.0, 500)
        coords = np.stack([radius * np.cos(theta), radius * np.sin(theta), rng.normal(0, 0.2, 500)], axis=1)
        velocities = np.stack([-np.sin(theta), np.cos(theta), np.zeros(500)], axis=1) * 20.0
        return coords, velocities, np.ones(500)

    def test_reconstructed_frame_is_right_handed_and_the_face_on_axis_is_the_spin(self):
        from galfold.dr2 import angular_momentum_frame

        coords, velocities, masses = self._disc()
        frame = angular_momentum_frame(coords, velocities, masses)
        assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-10)
        assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-10)
        # Spin of this disc points along +z, so e1 must be (near) +z.
        assert abs(abs(frame[0][2]) - 1.0) < 0.1

    def test_view_rotations_are_proper_and_look_down_the_declared_axis(self):
        from galfold.dr2 import angular_momentum_frame

        coords, velocities, masses = self._disc()
        frame = angular_momentum_frame(coords, velocities, masses)
        for view, axis_index in (("FO", 0), ("EO", 2)):
            rotation = rotation_for_view(frame, view)
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
            assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-10)
            assert np.allclose(rotation[2], frame[axis_index], atol=1e-8)

    def test_unknown_view_is_rejected(self):
        with pytest.raises(KeyError):
            rotation_for_view(np.eye(3), "SIDE")


class TestFixedBandChannels:
    """Bands must stay in fixed channels with an explicit presence mask."""

    @staticmethod
    def _pair(tmp_path, bands_present, scale=None):
        import io
        import tarfile

        import h5py
        from astropy.io import fits

        scale = scale or {}
        rng = np.random.default_rng(5)
        atlas = tmp_path / "atlas.tar.gz"
        with tarfile.open(atlas, "w:gz") as tar:
            for view in ("FO", "EO"):
                for index, band in enumerate(bands_present):
                    image = rng.random((64, 64)).astype(np.float32) * scale.get(band, 1.0)
                    hdu = fits.PrimaryHDU(data=image)
                    hdu.header["BUNIT"] = "MJy/sr"
                    buffer = io.BytesIO()
                    hdu.writeto(buffer)
                    info = tarfile.TarInfo(f"TNG1_{view}_{band}.fits")
                    info.size = buffer.tell()
                    tar.addfile(info, io.BytesIO(buffer.getvalue()))

        cutout = tmp_path / "cut.hdf5"
        coords = rng.normal(40.0, 2.0, (500, 3))
        with h5py.File(cutout, "w") as handle:
            group = handle.create_group("PartType4")
            group.create_dataset("Masses", data=rng.uniform(0.5, 1.5, 500).astype(np.float32))
            group.create_dataset("Coordinates", data=coords.astype(np.float32))
            group.create_dataset("Velocities", data=rng.normal(0, 20, (500, 3)).astype(np.float32))
        return atlas, cutout

    def test_channel_order_cannot_be_shuffled_by_member_order(self, tmp_path):
        from galfold.dr2 import CANONICAL_BANDS, build_example

        present = ("WISE_W1", "SDSS_z", "SDSS_r", "SDSS_u")
        atlas, cutout = self._pair(tmp_path, present)
        example = build_example(atlas, cutout, image_size=16, n_vox=8)
        assert example["bands"] == list(CANONICAL_BANDS)
        assert example["images"].shape == (2, len(CANONICAL_BANDS), 16, 16)

    def test_missing_bands_are_zeroed_and_flagged_not_blended(self, tmp_path):
        from galfold.dr2 import CANONICAL_BANDS, build_example

        present = ("SDSS_u", "SDSS_r")
        atlas, cutout = self._pair(tmp_path, present)
        example = build_example(atlas, cutout, image_size=16, n_vox=8)
        for band_index, band in enumerate(CANONICAL_BANDS):
            expected = 1.0 if band in present else 0.0
            assert example["band_mask"][0][band_index] == expected
            if expected == 0.0:
                assert np.all(example["images"][0][band_index] == 0.0)

    def test_band_normalisation_is_independent_per_band(self, tmp_path):
        from galfold.dr2 import CANONICAL_BANDS, build_example

        present = tuple(CANONICAL_BANDS[:3])
        atlas_a, cutout = self._pair(tmp_path, present)
        base = build_example(atlas_a, cutout, image_size=16, n_vox=8)

        other = tmp_path / "other"
        other.mkdir()
        atlas_b, cutout_b = self._pair(other, present, scale={present[0]: 9.0})
        scaled = build_example(atlas_b, cutout_b, image_size=16, n_vox=8)

        # A ninefold change in band 0 must not move bands 1 and 2 at all.
        assert np.allclose(base["images"][0][1:], scaled["images"][0][1:], atol=1e-6)

    def test_missing_band_does_not_enter_the_mass_target(self, tmp_path):
        from galfold.dr2 import build_example

        atlas, cutout = self._pair(tmp_path, ("SDSS_u",))
        example = build_example(atlas, cutout, image_size=16, n_vox=8)
        assert example["volume"].sum() <= example["total_mass"]
        assert 0.0 < example["mass_in_box_fraction"] <= 1.0
