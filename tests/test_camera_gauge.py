"""Tests of the camera-frame gauge: what is invariant, what is not.

The scientific point is that a five-direction configuration constrains the
*relative* geometry only. Pairwise angles survive any orthogonal transform, so
the configuration cannot identify absolute axes, handedness or the observer
sign. These tests assert both the invariances and the non-invariances, rather
than reproducing the implementation's own assumptions.
"""
import numpy as np
import pytest
from galfold import camera

ANGLES = {
    "O1": (60.279459, 99.800435),
    "O2": (98.997076, -19.706009),
    "O3": (109.839470, -146.239796),
    "O4": (30.457794, -94.086488),
    "O5": (149.542206, 85.913512),
}

def dot_matrix(vectors):
    v=np.asarray(vectors)
    return v@v.T

def directions(convention="z_x"):
    return [camera.unit_from_angles(*ANGLES[k],convention) for k in sorted(ANGLES)]

def random_rotation(seed=0):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(3,3)))
    q=q@np.diag(np.sign(np.diag(r)))
    return q*np.sign(np.linalg.det(q))

def random_reflection(seed=1):
    return random_rotation(seed)@np.diag([1.0,1.0,-1.0])

def test_pairwise_angles_are_invariant_under_rotation():
    base=dot_matrix(directions()); q=random_rotation()
    assert np.allclose(base,dot_matrix([q@d for d in directions()]),atol=1e-12)

def test_pairwise_angles_are_invariant_under_reflection():
    base=dot_matrix(directions()); q=random_reflection()
    assert np.allclose(base,dot_matrix([q@d for d in directions()]),atol=1e-12)
    assert np.linalg.det(q)<0

def test_pairwise_angles_are_invariant_under_axis_permutation():
    base=dot_matrix(directions())
    permutation=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
    assert np.allclose(base,dot_matrix([permutation@d for d in directions()]),atol=1e-12)

def test_configuration_cannot_distinguish_two_different_orthogonal_transforms():
    a=random_rotation(seed=2); b=random_reflection(seed=3)
    assert not np.allclose(a,b)
    assert np.allclose(dot_matrix([a@d for d in directions()]),
                       dot_matrix([b@d for d in directions()]),atol=1e-12)

def test_swapping_the_azimuth_axis_leaves_the_configuration_unchanged():
    assert np.allclose(dot_matrix(directions("z_x")),dot_matrix(directions("z_y")),atol=1e-12)
    assert np.allclose(dot_matrix(directions("equator_x")),dot_matrix(directions("equator_y")),atol=1e-12)

def test_polar_versus_equatorial_conventions_are_distinguishable():
    assert not np.allclose(dot_matrix(directions("z_x")),dot_matrix(directions("equator_x")),atol=1e-6)

def test_projection_changes_when_only_the_line_of_sight_is_rotated():
    rng=np.random.default_rng(7); coords=rng.normal(scale=5.,size=(4000,3))
    mass=np.full(4000,1.0); axis=camera.unit_from_angles(*ANGLES["O1"])
    a=camera.project(coords,mass,camera.basis_from_axis(axis))
    b=camera.project(coords,mass,camera.basis_from_axis(random_rotation()@axis))
    assert not np.allclose(a,b)

def test_projection_is_invariant_when_particles_and_full_basis_rotate_together():
    rng=np.random.default_rng(11); coords=rng.normal(scale=5.,size=(4000,3))
    mass=np.full(4000,1.0); basis=camera.basis_from_axis(camera.unit_from_angles(*ANGLES["O2"]))
    q=random_rotation(seed=5)
    a=camera.project(coords,mass,basis); b=camera.project(coords@q.T,mass,q@basis)
    assert np.allclose(a,b,atol=1e-10)

def test_basis_construction_is_not_equivariant_so_roll_must_be_calibrated():
    rng=np.random.default_rng(23); coords=rng.normal(scale=5.,size=(4000,3))
    mass=np.full(4000,1.0); axis=camera.unit_from_angles(*ANGLES["O2"]); q=random_rotation(seed=6)
    a=camera.project(coords,mass,camera.basis_from_axis(axis))
    b=camera.project(coords@q.T,mass,camera.basis_from_axis(q@axis))
    assert not np.allclose(a,b,atol=1e-6)

def test_line_of_sight_sign_is_not_identifiable_from_a_mass_map():
    rng=np.random.default_rng(13); coords=rng.normal(scale=5.,size=(4000,3))
    mass=np.full(4000,1.0); axis=camera.unit_from_angles(*ANGLES["O4"])
    plus=camera.project(coords,mass,camera.basis_from_axis(axis),flip=False)
    minus=camera.project(coords,mass,camera.basis_from_axis(-axis),flip=False)
    assert not np.allclose(plus,minus)
    minus_flipped=camera.project(coords,mass,camera.basis_from_axis(-axis),flip=True)
    assert np.allclose(minus_flipped,minus.T)

def test_basis_is_orthonormal_right_handed_and_aligned():
    axis=camera.unit_from_angles(*ANGLES["O3"]); basis=camera.basis_from_axis(axis,41.0)
    assert np.allclose(basis.T@basis,np.eye(3),atol=1e-12)
    assert np.linalg.det(basis)==pytest.approx(1.0,abs=1e-12)
    assert np.allclose(basis[:,2],axis,atol=1e-12)

def test_to_camera_frame_is_an_isometry_and_reproduces_the_image_axes():
    rng=np.random.default_rng(17); coords=rng.normal(scale=5.,size=(500,3))
    mass=np.full(500,1.0)
    gauge=camera.Gauge(view="X",theta_deg=0.0,phi_deg=0.0,convention="z_x",
      sign=1,flip=False,roll_deg=0.0,
      basis=tuple(tuple(r) for r in camera.basis_from_axis(np.array([0.,0.,1.]))))
    frame=camera.to_camera_frame(coords,gauge)
    assert np.allclose(np.linalg.norm(frame,axis=1),np.linalg.norm(coords,axis=1),atol=1e-12)
    direct=camera.project(coords,mass,gauge.matrix(),gauge.flip)
    via_frame=camera.project(frame,mass,np.eye(3),gauge.flip)
    assert np.allclose(direct,via_frame,atol=1e-10)

def test_fit_gauge_is_deterministic_and_never_optimizes_the_axis():
    rng=np.random.default_rng(19); coords=rng.normal(scale=4.,size=(3000,3))
    mass=np.full(3000,1.0); axis=camera.unit_from_angles(*ANGLES["O1"])
    reference=camera.project(coords,mass,camera.basis_from_axis(axis))
    mask=camera.radius_grid()<20.0
    first=camera.fit_gauge("O1",*ANGLES["O1"],coords,mass,reference,mask,rolls=np.arange(0.,360.,30.))
    second=camera.fit_gauge("O1",*ANGLES["O1"],coords,mass,reference,mask,rolls=np.arange(0.,360.,30.))
    assert first.to_dict()==second.to_dict()
    assert np.allclose(np.abs(first.matrix().T@axis),[0,0,1],atol=1e-9)
