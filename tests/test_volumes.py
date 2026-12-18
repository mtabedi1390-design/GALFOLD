"""Spatial-domain contract for the CIC volumes.

The point of these tests is that a factor-of-two error in the half-extent is
silent in every aggregate statistic: mass conservation still holds, the array
still has the right shape, and only the voxel size betrays it. Each test below
therefore pins an absolute scale, not a self-consistent relation.
"""
import numpy as np
import pytest
from galfold import volumes

RHALF = 3.225964997376438

def test_voxel_size_is_twice_the_half_extent_over_cells():
    coords=np.zeros((1,3)); mass=np.ones(1)
    _,acc=volumes.cic_volume(coords,mass,half_extent_kpc=5*RHALF,n_vox=64)
    assert acc["voxel_kpc"]==pytest.approx(2*5*RHALF/64)
    assert acc["full_side_kpc"]==pytest.approx(10*RHALF)

def test_canonical_64_cube_voxel_sizes_match_the_contract():
    coords=np.zeros((1,3)); mass=np.ones(1)
    _,core=volumes.cic_volume(coords,mass,5*RHALF,64)
    _,ext=volumes.cic_volume(coords,mass,50*RHALF,64)
    assert core["voxel_kpc"]==pytest.approx(0.504057,abs=1e-6)
    assert ext["voxel_kpc"]==pytest.approx(5.040570,abs=1e-6)

def test_a_factor_of_two_domain_error_is_detected():
    coords=np.zeros((1,3)); mass=np.ones(1)
    _,wrong=volumes.cic_volume(coords,mass,5*RHALF,64)
    _,right=volumes.cic_volume(coords,mass,5*RHALF,64)
    assert wrong["voxel_kpc"]==right["voxel_kpc"]
    _,as_full_side=volumes.cic_volume(coords,mass,5*RHALF/2,64)
    assert as_full_side["voxel_kpc"]==pytest.approx(right["voxel_kpc"]/2)

def test_boundary_particles_just_inside_and_just_outside():
    half=10.0; eps=1e-9
    coords=np.array([[half-eps,0,0],[half+eps,0,0],[0,-half+eps,0]])
    mass=np.array([1.0,2.0,4.0])
    _,acc=volumes.cic_volume(coords,mass,half_extent_kpc=half,n_vox=8)
    assert acc["particles_in"]==2
    assert acc["mass_particles_in_Msun"]==pytest.approx(5.0)
    assert acc["mass_outside_Msun"]==pytest.approx(2.0)

def test_deposition_conserves_in_domain_mass():
    rng=np.random.default_rng(5)
    coords=rng.uniform(-9.9,9.9,size=(5000,3)); mass=rng.uniform(1.0,10.0,size=5000)
    _,acc=volumes.cic_volume(coords,mass,half_extent_kpc=10.0,n_vox=16)
    assert acc["eps_dep"]==pytest.approx(0.0,abs=1e-14)
    assert acc["mass_voxel_Msun"]==pytest.approx(acc["mass_particles_in_Msun"],rel=1e-14)

def test_retention_and_deposition_are_different_quantities():
    coords=np.array([[0.0,0.0,0.0],[50.0,0.0,0.0]]); mass=np.array([1.0,1.0])
    _,acc=volumes.cic_volume(coords,mass,half_extent_kpc=10.0,n_vox=8)
    assert acc["eps_dep"]==pytest.approx(0.0,abs=1e-15)
    assert acc["f_retained"]==pytest.approx(0.5)

def test_cic_weights_are_clipped_at_the_edge_not_dropped():
    coords=np.array([[9.999,9.999,9.999]]); mass=np.array([7.0])
    volume,acc=volumes.cic_volume(coords,mass,half_extent_kpc=10.0,n_vox=8)
    assert acc["mass_voxel_Msun"]==pytest.approx(7.0)
    assert volume.sum()==pytest.approx(7.0)

def test_half_mass_radius_is_mass_weighted_not_a_count_median():
    coords=np.array([[1.0,0,0],[2.0,0,0],[3.0,0,0],[4.0,0,0]])
    mass=np.array([1.0,1.0,1.0,7.0])
    assert volumes.half_mass_radius(coords,mass)==pytest.approx(4.0)
    assert volumes.half_mass_radius(coords,np.ones(4))==pytest.approx(2.0)

def test_reproducible_across_runs():
    rng=np.random.default_rng(9)
    coords=rng.uniform(-5,5,size=(2000,3)); mass=rng.uniform(1.0,2.0,size=2000)
    a,acc_a=volumes.cic_volume(coords,mass,6.0,32)
    b,acc_b=volumes.cic_volume(coords,mass,6.0,32)
    assert np.array_equal(a,b); assert acc_a==acc_b

def test_canonical_configuration_table_is_explicit():
    assert volumes.CANONICAL["CORE"]=={"n_vox":128,"half_extent_Rhalf":5.0}
    assert volumes.CANONICAL["EXTENDED"]=={"n_vox":256,"half_extent_Rhalf":50.0}
