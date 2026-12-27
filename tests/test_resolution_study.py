"""Contract tests for the target-resolution study.

The tests assert the physical contract of the stored target: mass per voxel in ``Msun``,
density derived from mass and voxel volume, conservative downsampling by summation, exact
boundary conservation, determinism, and size semantics that cannot silently confuse 80 kpc
with 80 pixels (the earlier 800 -> 80 image defect).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "audit"))

import resolution_study as RS  # noqa: E402
from galfold import cohort_contract as CC  # noqa: E402


def cloud(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    radius = np.abs(rng.normal(0, 12.0, size=n))
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return radius[:, None] * direction, np.abs(rng.normal(1e7, 2e6, size=n))


@pytest.mark.parametrize("n_vox", [32, 64, 96, 128])
def test_shapes_voxel_size_and_volume(n_vox):
    rel, mass = cloud()
    grid, diagnostics = RS.deposit(rel, mass, n_vox)
    assert grid.shape == (n_vox,) * 3
    assert diagnostics["voxel_kpc"] == pytest.approx(80.0 / n_vox)
    assert diagnostics["voxel_volume_kpc3"] == pytest.approx((80.0 / n_vox) ** 3)
    # mass per voxel, not density
    assert grid.sum() == pytest.approx(diagnostics["in_domain_mass_msun"], rel=1e-12)
    assert diagnostics["renormalised"] is False
    # density is derived and integrates back to the same mass
    density = RS.density(grid, n_vox)
    assert density.sum() * (80.0 / n_vox) ** 3 == pytest.approx(grid.sum(), rel=1e-12)


def test_deposition_is_deterministic_and_checksums_are_stable():
    rel, mass = cloud()
    first, _ = RS.deposit(rel, mass, 64)
    second, _ = RS.deposit(rel, mass, 64)
    assert np.array_equal(first, second)
    assert RS.checksum(first) == RS.checksum(second)
    finer, _ = RS.deposit(rel, mass, 128)
    assert RS.checksum(first) != RS.checksum(finer)


def test_boundary_conservation_holds_at_every_resolution():
    # particles exactly on the domain faces and in the corners
    half = 40.0
    rel = np.array([[half, 0.0, 0.0], [-half, half, -half], [0.0, 0.0, 0.0],
                    [half, half, half]])
    mass = np.array([1.0, 2.0, 3.0, 4.0])
    for n_vox in (32, 64, 96, 128):
        grid, diagnostics = RS.deposit(rel, mass, n_vox)
        assert diagnostics["n_particles_in_domain"] == 4
        assert abs(diagnostics["relative_conservation_residual"]) < 1e-12
        assert grid.sum() == pytest.approx(10.0, rel=1e-12)


def test_conservative_downsampling_sums_mass_and_never_averages_density():
    rel, mass = cloud()
    fine, diagnostics = RS.deposit(rel, mass, 128)
    coarse = RS.conservative_downsample(fine, 2)
    assert coarse.shape == (64, 64, 64)
    assert coarse.sum() == pytest.approx(fine.sum(), rel=1e-12)
    assert coarse.sum() == pytest.approx(diagnostics["in_domain_mass_msun"], rel=1e-12)
    # the coarse voxel value is the sum of its eight children, not their mean
    assert coarse[0, 0, 0] == pytest.approx(fine[:2, :2, :2].sum(), rel=1e-12)
    with pytest.raises(ValueError):
        RS.conservative_downsample(fine, 3)


def test_size_semantics_are_explicit_not_implied():
    """80 kpc must never be confused with 80 pixels, at any resolution."""
    rel, mass = cloud()
    grid, _ = RS.deposit(rel, mass, 96)
    assert RS.EXTENT_KPC == 80.0
    assert grid.shape[0] == 96
    voxel = RS.EXTENT_KPC / grid.shape[0]
    assert voxel == pytest.approx(0.8333333, rel=1e-6)
    with pytest.raises(ValueError):
        RS.conservative_downsample(grid, 7)


def test_direct_and_downsampled_targets_agree_to_a_measurable_tolerance():
    rel, mass = cloud(6000)
    direct64, _ = RS.deposit(rel, mass, 64)
    fine128, _ = RS.deposit(rel, mass, 128)
    comparison = RS.compare_direct_and_downsampled(direct64, fine128, 128, 64)
    assert comparison["comparison_resolution"] == 64
    assert comparison["factor_fine"] == 2 and comparison["factor_coarse"] == 1
    # float64 summation order can differ by a few ulp; the relative difference must not
    assert abs(comparison["mass_difference_msun"]) / comparison["direct_mass_msun"] < 1e-12
    assert 0.0 <= comparison["relative_l1"] < 0.5
    assert comparison["peak_ratio"] > 0.5


def test_non_divisible_resolutions_meet_on_the_common_grid():
    """96 and 256 share no integer ratio; both are block-summed onto their common grid."""
    rel, mass = cloud(4000)
    g96, _ = RS.deposit(rel, mass, 96)
    g256, _ = RS.deposit(rel, mass, 256)
    assert RS.comparison_resolution(96, 256) == 32
    comparison = RS.compare_direct_and_downsampled(g96, g256, 256, 96)
    assert comparison["comparison_resolution"] == 32
    assert comparison["factor_fine"] == 8 and comparison["factor_coarse"] == 3
    assert abs(comparison["mass_difference_msun"]) / g96.sum() < 1e-12
    smoothed = RS.common_scale_difference(g96, g256, 96, 256)
    assert smoothed["comparison_resolution"] == 32
    assert 0.0 <= smoothed["relative_l1_after_smoothing"] < 0.5
    with pytest.raises(ValueError):
        RS.comparison_resolution(1, 96)


def test_radial_diagnostics_are_monotone_and_mass_weighted():
    rel, mass = cloud()
    grid, _ = RS.deposit(rel, mass, 64)
    profile = RS.radial_profile(grid)
    cumulative = np.asarray(profile["cumulative_fraction"])
    assert np.all(np.diff(cumulative) >= -1e-12)
    assert cumulative[-1] == pytest.approx(1.0, rel=1e-9)
    assert RS.half_mass_radius(grid) > 0.0


def test_occupancy_and_shape_diagnostics_are_finite():
    rel, mass = cloud()
    grid, _ = RS.deposit(rel, mass, 64)
    occ = RS.occupancy(grid)
    assert 0.0 <= occ["empty_voxel_fraction"] < 1.0
    assert occ["occupied_voxels"] > 0
    moments = RS.second_moments(grid)
    assert 0.0 < moments["q_b_over_a"] <= 1.0 + 1e-9
    assert 0.0 < moments["s_c_over_a"] <= moments["q_b_over_a"] + 1e-9
    m2 = RS.m2_amplitude(grid)
    assert len(m2["m2_amplitude"]) == len(m2["shell_r_kpc"])


def test_study_reports_every_resolution_and_the_finest_reference():
    rel, mass = cloud(3000)
    study = RS.resolution_study(rel, mass, resolutions=(32, 64), reference=128)
    assert set(study["resolutions"]) == {"32", "64", "128"}
    assert study["finest_reference"] == 128
    assert "direct_64_vs_downsampled_128" in study["comparisons"]
    assert "direct_32_vs_downsampled_128" in study["comparisons"]
    for row in study["resolutions"].values():
        assert row["conservation"]["renormalised"] is False
        assert abs(row["conservation"]["relative_conservation_residual"]) < 1e-9


def test_power_spectrum_and_smoothing_are_deterministic():
    rel, mass = cloud()
    grid, _ = RS.deposit(rel, mass, 64)
    assert RS.power_spectrum(grid) == RS.power_spectrum(grid)
    smooth = RS.gaussian_smooth(grid, 2.0)
    assert smooth.shape == grid.shape
    assert smooth.sum() == pytest.approx(grid.sum(), rel=1e-6)
    assert np.array_equal(smooth, RS.gaussian_smooth(grid, 2.0))
