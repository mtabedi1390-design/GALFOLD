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


def test_projection_uses_half_open_upper_edges_for_both_accounting_and_deposition():
    xyz = np.array([
        [-1.0, -1.0, 0.0],
        [ 1.0,  0.0, 0.0],
        [ 0.0,  1.0, 0.0],
        [-1.0,  0.0, 0.0],
        [ 0.0, -1.0, 0.0],
        [ 0.0,  0.0, 0.0],
    ])
    masses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = project_stellar_mass(
        xyz, masses, rotation=np.eye(3), pixels=np.int64(4), extent_kpc=(-1.0, 1.0)
    )
    assert result.input_mass_Msun == pytest.approx(21.0)
    assert result.in_grid_mass_Msun == pytest.approx(16.0)
    assert result.out_of_grid_mass_Msun == pytest.approx(5.0)
    assert result.deposited_mass_Msun == pytest.approx(16.0)
    assert float(result.mass_Msun.sum()) == pytest.approx(result.in_grid_mass_Msun)


def test_projection_rejects_boolean_pixel_count():
    xyz = np.zeros((1, 3))
    with pytest.raises(ValueError, match="positive integer"):
        project_stellar_mass(
            xyz, np.ones(1), rotation=np.eye(3), pixels=True, extent_kpc=(-1.0, 1.0)
        )
