"""Contract tests for the spatial domain: retention, per-face accounting and the
correspondence between the 3D target volume and the 80 x 80 kpc image aperture."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import spatial_domain as SD  # noqa: E402
from galfold import cohort_contract as CC  # noqa: E402

VIEWS = ("O1", "O2", "O3", "O4", "O5")
HALF = 40.0


def test_domain_extents_are_fixed_and_shared():
    assert SD.FOV_KPC == 80.0 and SD.HALF_KPC == HALF
    points = np.array([[HALF, 0.0, 0.0], [-HALF, HALF, -HALF], [HALF + 0.01, 0.0, 0.0]])
    assert SD.in_cube(points).tolist() == [True, True, False]
    # the cube corner (-40, 40, -40) is outside the inscribed sphere (|r| = 69.3 kpc)
    assert SD.in_sphere(points).tolist() == [True, False, False]
    # the sphere is the inscribed sphere: a cube corner is outside it
    corner = np.array([[HALF, HALF, HALF]])
    assert SD.in_cube(corner)[0] and not SD.in_sphere(corner)[0]


def test_centring_is_the_coordinate_origin_and_symmetric():
    symmetric = np.array([[5.0, -5.0, 5.0], [-5.0, 5.0, -5.0]])
    assert SD.in_cube(symmetric).all()
    assert SD.in_sphere(symmetric).all()
    far = np.array([[41.0, 0.0, 0.0], [-41.0, 0.0, 0.0]])
    assert not SD.in_cube(far).any()


def test_retention_is_exact_and_never_renormalised():
    rel = np.array([[0.0, 0.0, 0.0], [45.0, 0.0, 0.0], [0.0, 60.0, 0.0]])
    mass = np.array([1.0, 2.0, 4.0])
    cube = SD.retention(rel, mass, SD.CUBE)
    assert cube["in_domain_mass_msun"] == pytest.approx(1.0)
    assert cube["out_of_domain_mass_msun"] == pytest.approx(6.0)
    assert cube["total_mass_msun"] == pytest.approx(7.0)
    assert cube["renormalised"] is False
    assert cube["retained_fraction"] + cube["excluded_fraction"] == pytest.approx(1.0)


def test_per_face_accounting_identifies_which_face_loses_mass():
    rel = np.array([[45.0, 0.0, 0.0], [0.0, -50.0, 0.0], [0.0, 0.0, 0.0]])
    mass = np.array([3.0, 5.0, 7.0])
    faces = SD.face_losses(rel, mass)
    assert faces["+x"] == pytest.approx(3.0)
    assert faces["-y"] == pytest.approx(5.0)
    assert faces["+y"] == 0.0 and faces["-x"] == 0.0
    assert faces["+z"] == 0.0 and faces["-z"] == 0.0
    assert faces["total"] == pytest.approx(15.0)


def test_corner_particles_are_counted_on_two_faces_and_the_note_says_so():
    rel = np.array([[45.0, 45.0, 0.0]])
    mass = np.array([2.0])
    faces = SD.face_losses(rel, mass)
    assert faces["+x"] == pytest.approx(2.0) and faces["+y"] == pytest.approx(2.0)
    assert sum(v for k, v in faces.items() if k.startswith(("+", "-"))) > faces["total"]
    assert "do not sum" in faces["note"]


@pytest.mark.parametrize("view", VIEWS)
def test_sphere_always_projects_inside_the_aperture_but_the_cube_does_not(view):
    extent = SD.projected_extent_of_cube(view)
    assert extent["max_abs_depth_kpc"] <= HALF * np.sqrt(3) + 1e-9
    # every sphere point satisfies |p . x| <= |p| <= 40, so the sphere always fits
    assert extent["aperture_half_width_kpc"] == HALF
    if view in ("O1", "O2", "O3"):
        assert extent["projection_exceeds_aperture"] is True
        assert extent["max_abs_pixel_x_kpc"] > HALF


def test_aperture_volume_fraction_is_measured_not_assumed():
    for view in VIEWS:
        fraction = SD.aperture_volume_fraction(view=view, n=48)
        assert 0.0 <= fraction["fraction_of_cube_volume_outside_aperture"] < 0.5


@pytest.mark.parametrize("view", VIEWS)
def test_aperture_correspondence_separates_the_two_mismatches(view):
    depth = 120.0
    rel = np.array([[0.0, 0.0, 0.0], [45.0, 0.0, 0.0]])
    # a particle far along the viewing axis but inside the aperture
    frame = np.asarray(CC.camera_frame(view))
    far_along_view = (frame[2] * depth)[None, :]
    rel = np.vstack([rel, far_along_view])
    mass = np.array([1.0, 1.0, 4.0])
    result = SD.aperture_correspondence(rel, mass, view, depth_kpc=HALF)
    assert result["aperture_mass_from_outside_cube_msun"] > 0
    assert result["aperture_mass_from_outside_cube_fraction"] <= 1.0
    assert result["cube_mass_outside_aperture_msun"] >= 0.0
    assert result["matched_region_mass_msun"] <= result["aperture_mass_msun"]
    assert result["depth_truncation_kpc"] == HALF


def test_prism_contains_the_cube_along_the_view_axis_only():
    rel = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 45.0]])
    cube = SD.domain_mask(rel, SD.CUBE)
    prism = SD.domain_mask(rel, SD.PRISM, view="O1")
    # a point at 45 kpc along simulation z is outside the cube, and its prism membership
    # depends on the view's depth axis, which is exactly why the prism is not a shared target
    assert not cube[1]
    assert prism.shape == (2,)
    for view in VIEWS:
        mask = SD.domain_mask(np.zeros((3, 3)), SD.PRISM, view=view)
        assert mask.tolist() == [True, True, True]


def test_half_mass_radius_is_mass_weighted():
    rel = np.array([[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    assert SD.scale_radius_half_mass(rel, np.array([100.0, 1.0])) == pytest.approx(1.0)
    assert SD.scale_radius_half_mass(rel, np.array([1.0, 100.0])) == pytest.approx(10.0)
