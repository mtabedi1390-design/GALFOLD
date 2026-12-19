import numpy as np
import pytest

from galfold.projection import project_stellar_mass, sample_so3


def test_so3_sampling_is_seeded_and_proper():
    a = sample_so3(17)
    assert np.array_equal(a, sample_so3(17))
    assert np.allclose(a.T @ a, np.eye(3), atol=1e-12)
    assert np.linalg.det(a) == pytest.approx(1.0)


def test_projection_reports_crop_and_deposition_separately():
    xyz = np.array([[0.0, 0.0, 3.0], [0.5, -0.5, 0.0], [2.0, 0.0, 0.0]])
    mass = np.array([2.0, 3.0, 5.0])
    result = project_stellar_mass(xyz, mass, rotation=np.eye(3), pixels=4, extent_kpc=(-1, 1))
    assert result.input_mass_Msun == pytest.approx(10.0)
    assert result.in_grid_mass_Msun == pytest.approx(5.0)
    assert result.out_of_grid_mass_Msun == pytest.approx(5.0)
    assert result.deposited_mass_Msun == pytest.approx(5.0)
    assert result.mass_Msun.sum() == pytest.approx(result.deposited_mass_Msun)
    assert result.quantity == "intrinsic_projected_stellar_mass"


def test_projection_uses_half_open_domain_on_both_axes():
    lo, hi = -1.0, 1.0
    just_inside_lo = np.nextafter(lo, hi)
    just_outside_lo = np.nextafter(lo, -np.inf)
    just_inside_hi = np.nextafter(hi, lo)
    just_outside_hi = np.nextafter(hi, np.inf)
    xyz = np.array(
        [
            [lo, 0.0, 0.0],
            [just_inside_lo, 0.0, 0.0],
            [just_outside_lo, 0.0, 0.0],
            [hi, 0.0, 0.0],
            [just_inside_hi, 0.0, 0.0],
            [just_outside_hi, 0.0, 0.0],
            [0.0, lo, 0.0],
            [0.0, just_inside_lo, 0.0],
            [0.0, just_outside_lo, 0.0],
            [0.0, hi, 0.0],
            [0.0, just_inside_hi, 0.0],
            [0.0, just_outside_hi, 0.0],
            [0.25, -0.25, 0.0],
        ],
        dtype=np.float64,
    )
    masses = np.array(
        [
            0.5,
            1.25,
            2.0,
            3.75,
            5.5,
            7.25,
            0.875,
            1.625,
            2.75,
            4.5,
            6.25,
            8.75,
            10.0,
        ],
        dtype=np.float64,
    )
    expected_inside = np.array(
        [True, True, False, False, True, False, True, True, False, False, True, False, True]
    )

    result = project_stellar_mass(
        xyz, masses, rotation=np.eye(3), pixels=4, extent_kpc=(lo, hi)
    )

    expected_in_grid = float(np.sum(masses[expected_inside], dtype=np.float64))
    expected_out_of_grid = float(np.sum(masses[~expected_inside], dtype=np.float64))
    # Bound accumulation and subtraction roundoff by a conservative multiple
    # of N * float64 epsilon * the total-mass scale.
    mass_scale = float(np.sum(masses, dtype=np.float64))
    tolerance = 8 * len(masses) * np.finfo(np.float64).eps * mass_scale
    assert abs(result.in_grid_mass_Msun - expected_in_grid) <= tolerance
    assert abs(result.out_of_grid_mass_Msun - expected_out_of_grid) <= tolerance
    assert (
        abs(result.input_mass_Msun - (result.in_grid_mass_Msun + result.out_of_grid_mass_Msun))
        <= tolerance
    )
    assert abs(result.deposited_mass_Msun - result.in_grid_mass_Msun) <= tolerance


@pytest.mark.parametrize(
    "xyz,mass,rotation,pixels,extent",
    [
        (np.zeros((2, 2)), np.ones(2), np.eye(3), 2, (-1, 1)),
        (np.zeros((2, 3)), np.array([1.0]), np.eye(3), 2, (-1, 1)),
        (np.zeros((2, 3)), np.ones(2), np.zeros((3, 3)), 2, (-1, 1)),
        (np.zeros((2, 3)), np.ones(2), np.eye(3), 0, (-1, 1)),
    ],
)
def test_projection_rejects_invalid_contracts(xyz, mass, rotation, pixels, extent):
    with pytest.raises(ValueError):
        project_stellar_mass(xyz, mass, rotation=rotation, pixels=pixels, extent_kpc=extent)
