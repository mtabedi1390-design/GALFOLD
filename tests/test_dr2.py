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
